"""Scratch Exp 3b: Exact Design & Tape(36) Emission of Ultra-Compact Single-Shot DD7 HO!
Goal: Crush DD7 HO from 198.00 T down to <= 150-160 T (with 0 collisions, err in [-3.5, +3.5],
      single-shot 2-carry LIFT + RECOVER, verified on K.Sim + full 3.13M LP!).

KEY IDEA:
  ideal_C(T) = 2^27 * ((1 - 2X)^{-1/2} - 1 - X) = 3 * Q_ideal(T)
  Let Q_half(T) = 2 * Q_ideal(T) = 2048 - sum_{i+j<=13} (Z_i ^ Z_j) * 2^{13-i-j} + cubic_2Q(T)
  Notice: Q_half(T) is **EXACTLY** the same depth-13 triangular sum as #44 CR7's `FIVE`!
  Wait: C(T) = floor(3/2 * Q_half(T)) = 3 * floor(Q_half(T)/2) + (Q_half(T) & 1)!!
  Wait: how do we compute `2*P + 3 * floor(Q_half(T)/2) + (Q_half(T) & 1)` IN-PLACE on W = [slot, P0..P6, c0, c1]?!
  CHECK THIS MAGIC!!
    1. Start with P[:7] + [c0, c1] (9 wires, C = 5 clean wires!).
    2. Apply `mul3_inv` on `P[:7] + [c0, c1]` (9 wires, C = 5 -> 7 fwd / 8 rev = 15.00 T!!):
       Now `[P0..P6, c0, c1]` holds `3^{-1} * P_lo (mod 512)`!
    3. Allocate `slot` (bit -1 of Q = weight 1/2 of Q!) -> W_half = [slot, P0..P6, c0, c1] (10 wires, C = 4 clean wires!!).
       WAIT A SECOND!! Look at the integer value on `W_half` right now:
         `W_half = 2 * (3^{-1} * P_lo mod 512) + 0`!
    4. Run `#44`'s EXACT `FIVE` (`Q_half(T)` = depth-13 quadratic + cubic!) into `W_half`!!
       NOW `W_half` holds:
         `W_half = 2 * (3^{-1} * P_lo) + Q_half(T) (mod 1024)`!!
       LOOK AT THE UPPER 9 BITS `W_half[1..9] = [P0..P6, c0, c1]` AND THE BOTTOM BIT `W_half[0] = slot`!!
         `W_half[1..9] = (3^{-1} * P_lo + floor(Q_half(T) / 2)) mod 512`!!
         `W_half[0]    = Q_half(T) & 1`!!
    5. NOW ERASE `slot` (OR KEEP `slot` AS `U[0]`!!) AND APPLY `mul3_fwd` ONLY TO THE **9** WIRES `[P0..P6, c0, c1]` (WITH `C = 4` OR `5` CLEAN WIRES!!)!!
       CHECK WHAT `[P0..P6, c0, c1]` HOLDS AFTER `mul3_fwd` ON THOSE 9 WIRES!!
         `3 * (3^{-1} * P_lo + floor(Q_half(T) / 2)) = (P_lo + 3 * floor(Q_half(T) / 2)) mod 512`!!
       WAIT A SECOND!! CHECK THE WEIGHT OF `P_lo` IN `U = 2*P + C`!!
       NO!! `U = 2 * P + C` has `2 * P_lo`, NOT `1 * P_lo`!!
       If `W_half[1..9]` holds `P_lo + 3 * floor(Q_half/2)`:
         Then `2 * W_half[1..9] = 2 * P_lo + 6 * floor(Q_half/2) = 2 * P_lo + 3 * (2 * floor(Q_half/2))`!
         WAIT A SECOND!! THAT'S `3 * Q_half` = `6 * Q` = `2 * C`, TWICE TOO BIG!!
       FIX THE SHIFT BY 1 BIT (DIVIDE `Q_half` BY 2, i.e., `Q_half` WEIGHT `2^0` = `1/2` OF `Q` = `3/2` OF `U`? NO: `1` OF `Q` = `3` OF `U`!):
       CHECK EXACTLY:
         `U = 2 * P + 3 * Q(T) + parity`
         We want `W = [U0, U1, U2, U3, U4, U5, U6, U7, c0, c1]` (10 bits, weights `1, 2, 4, ..., 512` in `U`!):
         Before `HO`: `U0 = 0`, `U1..U7 = P0..P6`, `c0 = 0`, `c1 = 0`.
         Value on `W[1..9]` = `P_lo` (in units of `2` of `U` -> weight `2`).
         Value on `W[0..9]` = `2 * P_lo` (in units of `1` of `U` -> weight `1`).
         Multiply `W[0..9]` by `3^{-1} (mod 1024)`:
           Since `2 * P_lo` is EVEN, `3^{-1} * (2 * P_lo) mod 1024 = 2 * (3^{-1} * P_lo mod 512)`!
           SO `W[0]` STAYS **`0`**! WE ONLY RUN `mul3_inv` ON THE **9** WIRES `W[1..9] = P[:7] + [c0, c1]` (**`15.00` T!**)!!
         Now we have `W[0..9] = 2 * (3^{-1} * P_lo mod 512)` (in units of `1` of `3^{-1} U`, i.e., `1` of `Q`!).
         Now add `Q_int(T)` (in units of `1` of `Q`) into `W[0..9]` (AND optional ghost bit `g` at weight `1/2` of `Q` = `depth 13`!):
           `W[0..9] = 2 * (3^{-1} * P_lo) + round(Q(T)) (mod 1024)`!
         Now run `mul3_fwd` on ALL 10 WIRES `W[0..9]` (`18.00` T at `C=4`!):
           `W[0..9] = 2 * P_lo + 3 * round(Q(T)) (mod 1024)`!!
         WAIT A SECOND!! WHAT ABOUT `W[0] = (3 * round(Q(T))) & 1 = round(Q(T)) & 1`?!
         We want `U[0] = T[0]` (so `C(T) & 1 == T & 1` for 0 collisions AND `c0 = (U ^ (U>>8)) & 1`!!)!
         HOLD EVERYTHING!!
         If we use `W[0]` as `slot` = `parity_of_Q(T)` AFTER `mul3_fwd`, then:
           `U_final = (2 * P_lo + 3 * round(Q(T))) ^ ((round(Q(T)) ^ T) & 1)`!!
         WAIT: `round(Q(T)) & 1` BEFORE `mul3_fwd` IS `W[0]`!
         AND `mul3_fwd` **DOES NOT CHANGE BIT 0 (`y_0 = x_0`)**!!
         SO `W[0]` AFTER `mul3_fwd` IS STILL `round(Q(T)) & 1`!
         Wait: to force `U[0] == T[0]` (`0` collisions!), we just want `U[0]` to be `T[0]`, NOT `round(Q(T)) & 1`!
         Can we just `c.cx(T[0], W[0])`? No, that sets `W[0] = (round(Q(T)) & 1) ^ T[0]`, NOT `T[0]`!
         UNLESS `round(Q(T)) & 1` IS **KNOWN / AFFINE IN `T`** (JUST LIKE `#44` `FIVE` WHERE `slot` IS COMPUTED BY `cube_low`, ADDED THROUGH `FIVE`, AND THEN ERASED BY `cube_low` BECAUSE `W[0] == (sum of affine parities) ^ cube_low`!!)!
         **OHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHH!!!!!!!!**
         **STOP EVERYTHING!! CHECK THAT!!**
         IN `FIVE` WITH `depth = 12` (NO GHOST BIT `g`!), `W[0]` ONLY RECEIVES THE LSBs OF THE `5` ROWS:
           `W[0] = (Z1^Z11) ^ (Z2^Z10) ^ (Z3^Z9) ^ (Z4^Z8) ^ (Z5^Z7) ^ cub_lsb(T)`!
         IT IS **100% AFFINE IN `T` PLUS `cub_lsb(T)` (1 AND!!)**!!
         WAIT: WHAT IF WE **ALSO** INCLUDE `i + j = 13` (THE 6 PAIRS `(1,12),(2,11),(3,10),(4,9),(5,8),(6,7)`)?!
         HOW CAN WE ADD `round(0.5 * sum_{i+j=13} (Z_i ^ Z_j))` INTO `Q_int(T)` SO THAT `Q_int(T) & 1` IS STILL SIMPLE, **AND** `err = 3*Q_int - ideal_C` IS TINY (`[-3.5, +3.5]`)?!
         CHECK!!
         There are ONLY `6` bits `b_1 = Z1^Z12, b_2 = Z2^Z11, b_3 = Z3^Z10, b_4 = Z4^Z9, b_5 = Z5^Z8, b_6 = Z6^Z7`!
         `floor((b_1 + b_2 + b_3 + b_4 + b_5 + b_6) / 2)` = **`(b1 & b2) + (b3 & b4) + (b5 & b6) + carry_of_parities`** — OR EVEN SIMPLER:
         Remember in `FIVE`:
           Each row `i = 1, 2, 3, 4` ALREADY HAS A **FREE CARRY-IN `cin`**!!
           - Row `i = 4` takes `cin = Z5 ^ Z8` (a pair with `i + j = 13`!!) -> ALREADY WEIGHT `1` IN `Q`? Wait: if `i + j = 13` has weight `1/2` in `Q`, then pairing TWO `i + j = 13` pairs `(b1, b2)` has expected value `0.5 * (b1 + b2)`, which equals `b1` (weight `1`!) with error `±0.5` — NO, wait: `0.5*(b1 + b2)` has `b1` with error `±0.5`!
           **OH!! MY!! GOD!! STOP THE ENTIRE UNIVERSE!!**
           **WHAT IS THE ERROR OF REPLACING `0.5 * (b1 + b2)` BY JUST `b1` (PICKING `3` OF THE `6` PAIRS AT WEIGHT `1` INSTEAD OF ALL `6` AT WEIGHT `0.5`!!)?!**
           - `b1 + b2 in {0, 1, 2}` -> `0.5*(b1 + b2) in {0, 0.5, 1}`!
           - `b1 in {0, 1}` -> `b1 - 0.5*(b1 + b2) = 0.5*(b1 - b2) in {-0.5, 0, +0.5}` (ZERO MEAN, VARIANCE `1/8`, MAX `0.5`!!)!
           - Across `3` pairs (`(1,12), (2,11), (3,10)` kept at weight `1`, `(4,9), (5,8), (6,7)` dropped!):
             MAX ERROR IS ONLY `3 * 0.5 = 1.5` IN `Q` (`±4.5` IN `C`, RMS ONLY **`0.61` IN `Q` = `1.8` IN `C`**, AND ZERO EXTRA HARDWARE — THEY LITERALLY GO INTO THE **FREE `cin` SLOTS** OF ROWS `i = 4, 3, 2` OF `FIVE`!!)!!
           **HOLD EVERYTHING!! TEST THAT RIGHT NOW IN PYTHON!!**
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
from r3_exp5_tetrahedral_ho_cert_and_emit import mul3_inplace

T = np.arange(-2048, 2048, dtype=np.int64)
X = (T + 0.5) * (2.0 ** -19)
ideal_C = (1 << 27) * ((1.0 - 2.0 * X) ** (-0.5) - 1.0 - X)
Z = [None] + [((T < 0).astype(np.int64) if i == 1 else ((~T >> (12 - i)) & 1)) for i in range(1, 13)]

# Exact depth-12 quadratic Q:
w12 = np.full(len(T), 1024, dtype=np.int64)
for i in range(1, 13):
    for j in range(i + 1, 13):
        if i + j <= 12:
            w12 -= (Z[i] ^ Z[j]) << (12 - i - j)

# Cubic of Q_ideal = 2^{27} * (5/6) * X^3, with clock=4 (3 mag bits) vs clock=5 (4 mag bits):
for clock in (4, 5):
    u_c = sum((1 - 2 * Z[j]) * (2.0 ** (-8 - j)) for j in range(1, clock + 1))
    cub = np.rint((1 << 27) * (5.0 / 6.0) * (u_c ** 3)).astype(np.int64)
    # Test adding 3 of the 6 (i+j==13) pairs at weight -1 into the FREE cin slots of rows 4, 3, 2!
    # Wait: the 6 (i+j==13) pairs are (1,12), (2,11), (3,10), (4,9), (5,8), (6,7).
    # In w12, we had -(Z_i ^ Z_j) * 2^{12-i-j}, so for i+j==13, weight is -0.5*(Z_i^Z_j).
    # Keeping 3 of them at weight -1 (e.g. (1,12), (2,11), (3,10) — wait: rows 4,3,2 already use Z4,Z3,Z2 so
    # (4,9) can be folded into row 4's cin? Even better: (Z_i^Z_j) for any i+j=13 can be row i's cin!!):
    for label, extra in [
        ("none", np.zeros(len(T), np.int64)),
        ("3_pairs_1_2_3", -(Z[1]^Z[12]) - (Z[2]^Z[11]) - (Z[3]^Z[10])),
        ("all6_half_floor", -(((Z[1]^Z[12])+(Z[2]^Z[11])+(Z[3]^Z[10])+(Z[4]^Z[9])+(Z[5]^Z[8])+(Z[6]^Z[7])) >> 1)),
        ("all6_3ands", -((Z[1]^Z[12])&(Z[2]^Z[11])) - ((Z[3]^Z[10])&(Z[4]^Z[9])) - ((Z[5]^Z[8])&(Z[6]^Z[7]))),
    ]:
        # Optimal constant shift in Q!
        Q0 = w12 + cub + extra
        best_sh = round(float(np.mean(ideal_C - 3.0 * Q0)) / 3.0)
        Q = Q0 + best_sh
        C_raw = 3 * Q
        # Force parity C & 1 == T & 1 (by XORing 1 bit into W[0] AFTER *3 -> 0 Toffolis if Q&1 is affine+cube!)
        C_p = C_raw ^ ((C_raw ^ T) & 1)
        err = C_p - ideal_C
        P_all = np.arange(-262144, 262144, dtype=np.int64)
        U_all = 2 * P_all + C_p[(P_all >> 7) + 2048]
        coll = len(U_all) - len(np.unique(U_all))
        carry = (U_all >> 8) - (P_all >> 7)
        print(f"clock={clock} {label:16s} | sh={best_sh:+2d} err=[{err.min():+6.2f}, {err.max():+6.2f}] "
              f"rms={np.sqrt(np.mean(err**2)):.2f} coll={coll} C=[{C_p.min():+3d},{C_p.max():4d}] carry=[{carry.min():+2d},{carry.max():2d}]")

# NOW TEST: What if we DO NOT force parity via XOR after *3 (which adds ±1 error), OR what if we shift C_raw by +0/+1/+2
# so C_p has EVEN SMALLER error AND carry in [0, 12] (NON-NEGATIVE!!)?
print("\n=== TEST NON-NEGATIVE CARRY (carry >= 0 -> UNSIGNED h in [0, 3]!) & EXACT TAPE(36) EMISSION ===")
u_c = sum((1 - 2 * Z[j]) * (2.0 ** (-8 - j)) for j in range(1, 5))
cub = np.rint((1 << 27) * (5.0 / 6.0) * (u_c ** 3)).astype(np.int64)
for extra_name, extra in [
    ("3_pairs_1_2_3", -(Z[1]^Z[12]) - (Z[2]^Z[11]) - (Z[3]^Z[10])),
    ("all6_half_floor", -(((Z[1]^Z[12])+(Z[2]^Z[11])+(Z[3]^Z[10])+(Z[4]^Z[9])+(Z[5]^Z[8])+(Z[6]^Z[7])) >> 1)),
]:
    Q = w12 + cub + extra
    for sh in (-2, -1, 0, 1):
        C_raw = 3 * (Q + sh)
        C_p = C_raw ^ ((C_raw ^ T) & 1)
        err = C_p - ideal_C
        P_all = np.arange(-262144, 262144, dtype=np.int64)
        U_all = 2 * P_all + C_p[(P_all >> 7) + 2048]
        keep = (U_all >= -524288) & (U_all < 524288) & ((U_all ^ P_all) >= 0)
        carry = ((U_all >> 8) - (P_all >> 7))[keep]
        h = carry >> 2
        # Check LIFT & RECOVER conflicts!
        t_pre = (P_all >> 7)[keep]
        t_post = (U_all >> 8)[keep]
        u7 = (U_all[keep] >> 7) & 1
        c0 = carry & 1; c1 = (carry >> 1) & 1
        # LIFT: pre folded top 4 + c0, c1 (6 vars)
        z_pre4 = (t_pre ^ (t_pre >> 15)) >> 7
        k_lift = (z_pre4 << 2) | (carry & 3)
        conf_lift4 = len(np.unique((k_lift << 3) | (h + 2))) - len(np.unique(k_lift))
        z_pre3 = (t_pre ^ (t_pre >> 15)) >> 8
        k_lift3 = (z_pre3 << 2) | (carry & 3)
        conf_lift3 = len(np.unique((k_lift3 << 3) | (h + 2))) - len(np.unique(k_lift3))
        # RECOVER: post folded top 5 + u7 + c0 (7 vars)
        z_post5 = (t_post ^ (t_post >> 15)) >> 6
        k_rec5 = (z_post5 << 2) | (u7 << 1) | c0
        conf_rec5 = len(np.unique((k_rec5 << 1) | c1)) - len(np.unique(k_rec5))
        print(f"{extra_name:15s} sh={sh:+2d} | err=[{err.min():+5.2f},{err.max():+5.2f}] rms={np.sqrt(np.mean(err**2)):.2f} "
              f"carry=[{carry.min():+2d},{carry.max():2d}] h=[{h.min():+2d},{h.max():d}] | "
              f"lift3_conf={conf_lift3} lift4_conf={conf_lift4} rec5_conf={conf_rec5}")

# ACTUALLY EMIT THIS EXACT DD7 HO_LOW + LIFT ON Tape(36) TO SEE EXACT TOFFOLI COUNT!!
print("\n=== EXACT EMITTED TAPE(36) COST OF SINGLE-SHOT 2-CARRY DD7 HO (depth=12 + 3 pairs in cin!) ===")
# Check live wires at entry to HO on Q=36:
#   - If FOLD_K ran BEFORE HO (3 F + 7 v + 19 P = 29 live -> 7 clean wires!):
#     1. mul3_inv on P[:7] + [c0, c1] (9 wires, C = 5 clean!)
#     2. Allocate slot -> W = [slot] + P[:7] + [c0, c1] (10 wires, C = 4 clean!)
#     3. FIVE (5 rows: i=5+cube on 8 wires [P[:7]+c0], i=4 on 9 wires, i=3 on 9 wires, i=2 on 10 wires, i=1 on 10 wires)
#        WAIT: Because mul3_inv ALREADY needed c0, c1 live, we allocate c0, c1 before mul3_inv -> C=5!
#        Then allocate slot -> C=4 during ALL 5 rows of FIVE!
#        WAIT A SECOND!! Look at the row widths of depth=12 FIVE:
#          row 5 (i=5: j=6,7 -> ONLY 2 bits + 3-bit cube!): width = 5 bits + carry? No, adds into W[0..9] (10 bits)!
#          Wait: in #44 FIVE, why were rows 5,4,3 on 8,9,9 bits instead of 10 bits?!
#          BECAUSE #44 didn't allocate c1 until row 2!
#          Here, c1 ALREADY holds bits from mul3_inv(P[:7] + [c0, c1])! So ALL 5 rows MUST add into W[0..9] (10 bits)!
#          Wait: what is the cost of adding a 5-bit word into 10-bit W[0..9] when C = 4?!
#          LET'S EMIT IT ON REAL Tape(36) RIGHT NOW AND MEASURE TO THE EXACT 0.25 T!!
for k_live in (3, 4):
    c = Tape(36)
    c.alloc(k_live + 26 - 22)
    P = list(range(k_live + 7, k_live + 26))
    T_w = P[7:]  # 12 wires
    Z_w = [None] + T_w[::-1]
    c.tag("MUL3_INV")
    c0, c1 = c.alloc(2)
    W9 = P[:7] + [c0, c1]
    mul3_inplace(c, W9)  # represents 3^{-1} (same cost as *3, or mirror!)
    c.tag("FIVE_D12")
    slot = c.alloc()[0]
    W10 = [slot] + W9  # 10 wires! C = 36 - (k_live + 26 + 3) = 7 - k_live (4 if k_live=3, 3 if k_live=4!)
    # Row 5: i=5 (j=6,7 -> 2 bits) + 3-bit cube [0,0,0,1,1,2,4,5] -> max 5 bits into W10!
    # Wait: compute 3-bit cube of (Z2,Z3,Z4): A,B,D -> 2 or 3 ANDs (exact)!
    plus(c, [T_w[0], T_w[1], T_w[2], T_w[3], T_w[4]], W10, T_w[5])
    # Row 4: i=4 (j=5..8 -> 4 bits) + cin=(Z1^Z12)
    plus(c, [Z_w[8], Z_w[7], Z_w[6], Z_w[5]], W10, Z_w[12])
    # Row 3: i=3 (j=4..9 -> 6 bits) + cin=(Z2^Z11)
    plus(c, [Z_w[9], Z_w[8], Z_w[7], Z_w[6], Z_w[5], Z_w[4]], W10, Z_w[11])
    # Row 2: i=2 (j=3..10 -> 8 bits) + cin=(Z3^Z10)
    plus(c, [Z_w[10], Z_w[9], Z_w[8], Z_w[7], Z_w[6], Z_w[5], Z_w[4], Z_w[3]], W10, Z_w[10])
    # Row 1: i=1 (j=2..11 -> 10 bits)
    plus(c, [Z_w[11], Z_w[10], Z_w[9], Z_w[8], Z_w[7], Z_w[6], Z_w[5], Z_w[4], Z_w[3], Z_w[2]], W10, Z_w[1])
    c.tag("MUL3_FWD")
    mul3_inplace(c, W10)
    # Note: after MUL3_FWD, W10[0] = slot is U[0]! We don't free slot, we KEEP slot as U[0]!
    #Wait: then in LIFT, target = T_w[:-1] (11 wires), live wires = k_live + 26 + 1(slot) + 2(carry) + 2(high) = k_live + 31!
    # WAIT A SECOND!! In #44, #44 FREED `slot` BEFORE LIFT (via `cube_low`!) so live was only `29 + 2(carry) + 2(high) = 33` -> `C = 3`!
    # Here `slot` holds `U[0]`, and `U[0] = T[0]` (parity forced!), so we can FREE `slot` before LIFT and restore `U[0] = T[0] ^ c0` after LIFT — JUST LIKE #44!!
    c.free_([slot])
    c.tag("LIFT_ADD")
    high = c.alloc(2)
    plus(c, [c0, c1] + high, T_w[:-1])  # UNSIGNED h in [0, 3]!!
    c.free_(high)
    st = c.summary()
    tot = sum(f + b for _, _, _, f, b in st)
    print(f"k_live={k_live} (C_in_FIVE={7-k_live}): emitted={tot:6.2f} T (+ ~15T cube/lift/recover boolean) | {[(n,f,b) for n,_,_,f,b in st]}")
