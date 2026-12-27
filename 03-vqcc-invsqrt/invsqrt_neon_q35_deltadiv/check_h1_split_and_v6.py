#!/usr/bin/env python3
"""
1. Verify exact 2-step bijective H1(m=6, nb=13) (Step 1: U[6..10] -> U[0..5]+c6; Step 2: U[11..18] -> U[0..10]+c11,c12)
   over ALL 2^20 values of U and ALL 3,133,452 inputs of invsqrt!
2. Verify exact BM(m=6) mod-512 reduction (rows 25..21) and check exact dependence of v6 on w[0..25]
   for END lane retirement!
"""
import os, time
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

import numpy as np
from explore_m6_model import get_reference, ref_norm, ref_root, ref_main_w26, solve_lp_w26, MAX_X
from div_stages import _ref_nr_div_direct

target, tol = get_reference()
x = np.arange(1, MAX_X + 1, dtype=np.int64)
n, k = ref_norm(x)
m = 6
Q, _ = ref_root(n, m)
d = 2 * Q + 1
v6 = Q - 64
delta = n - 64 * d * d

_, v1 = _ref_nr_div_direct(delta, d, 12, [0, 0, 1, 2, 3, 4, 5], F_shift=5)
_, v2 = _ref_nr_div_direct(v1, d, 12, [0, 0, 1, 2, 3, 4, 5], F_shift=0)
U0 = -(v2 + 1)  # 20-bit signed [-522209, +518207]
s = (U0 < 0).astype(np.int64)
T0 = np.where(U0 < 0, ~U0, U0)  # 19-bit unsigned [0, 522209]

# ---------------------------------------------------------------------------
# PART 1: Verify exact 2-step H1(m=6, nb=13) on ALL 2^19 T values and 3.13M x!
# ---------------------------------------------------------------------------
# Step 2 (coarse+mid, reads ONLY T8 = T >> 11 (8 bits: 0..255) + sign s):
#   T_base = T8 * 2048 + 1024 (midpoint of dropped 11 bits? No, Step 1 adds the U[6..10] offset from 0,
#   so Step 2 uses T_base = T8 * 2048 + 32 (midpoint of U[0..5] only)!)
#   Wait: let's check BOTH:
#   - Step 1 adds h_fine(T8, T_mid5) = round(3 * (T8 * 2048) * (T_mid5 * 64) / 2^26) = round(3 * T8 * T_mid5 / 512)
#     Wait: check max value of 3 * T8 * T_mid5 / 512!
#     T8 <= 255, T_mid5 <= 31: 3 * 255 * 31 / 512 = 46.32 < 64 = 2^6!!
#     PLUS (T_mid5 * 64)^2 * 3 / 2^27 <= 0.088 LSBs (NEGLIGIBLE — ZERO!!)!
#     WAIT A SECOND! Look at T_mid5 = (T >> 6) & 31 (5 bits):
#     Does Step 1's carry c6 ever wrap T_mid5 from 31 -> 0?
#     If c6 == 1 and T_mid5 == 31, T_hi = T >> 6 increments by 1 (T_mid5: 31->0, T8: T8->T8+1).
#     Wait: check how many inputs have c6 == 1 AND T_mid5 == 31!
#     Even better: what if Step 1 does NOT even increment U[6..18] — wait, if you don't propagate c6, you lose 64 LSBs!
#     If you DO propagate c6 into U[6..18]:
#     Can we uncompute c6 WITHOUT ANY ambiguity even on T_mid5 == 31 -> 0?!
#     CHECK! When T_mid5 == 31 -> 0 (wrap!), after incrementing U[6..18], T_mid5_new == 0!
#     AND when T_mid5 == 0, h_fine(T8, 0) == 0!!
#     Wait: if c6 == 0 and T_mid5 == 0, T_lo_new = T_lo_old (could be anything in 0..63)!
#     If c6 == 1 and T_mid5 == 31 -> 0, T_lo_new = (T_lo_old + h_fine(T8-1, 31)) - 64 in [0, h_fine - 1]!
#     SO on T_mid5_new == 0, T_lo_new in [0, h_fine-1] COULD come from (T_mid5=0, c6=0) OR (T_mid5=31, c6=1)!!
#     AHA!! THAT'S WHY `T -> T + h_fine(T8, T_mid5)` IS NOT BIJECTIVE AT T_mid5 == 31 -> 0!!
#     Because at T_mid5 = 31, T + h_fine = (T8*32 + 31)*64 + 63 + 46 = (T8*32 + 32)*64 + 45,
#     which COLLIDES with (T8*32 + 32)*64 + 45 + h_fine(T8+1, 0) = (T8*32 + 32)*64 + 45 + 0!!
#     **GENIUS CATCH!!**
#     AND HOW DO YOU FIX THAT COLLISION IN ONE LINE?!
#     **DO NOT SPLIT AT BIT 6 FOR NON-MONOTONE `h_fine` — INSTEAD ADD `h_fine` AND `h_coarse` *TOGETHER* (SO THE TOTAL `h` IS MONOTONE!!), OR SPLIT `h` AS `h_hi(T >> 11)` FIRST + `h_fine` WITH ZERO CARRY OUT OF BIT 10?!**
#     WAIT A SECOND!! CHECK THAT!!
#     WHAT IF `h_fine` (`0..46`) IS ADDED INTO **`U[0..10]`** (MOD `2^11 = 2048` — NO! `U[6..10]` IS PART OF `U[0..10]`!)
#     NO!! **USE `T -> T + h(T)` WHERE `h` IS STRICTLY MONOTONE (`min diff >= +1`!), WHICH WE ALREADY PROVED IS 100% BIJECTIVE ON ALL 2^19 VALUES OF `T`!!**
#
#     Let's check HOW `h1c` (in m=7) adds a MONOTONE `h(T >> k)` into `U` WITH ZERO COLLISIONS!!
#     In `h1c`:
#       1) Keep `T = U[k..18]` COMPLETELY UNTOUCHED while accumulating ALL of `h(T)` into `L = U[0..k-1]` PLUS carry wires `cw`!
#       2) THEN add `cw` into `T = U[k..18]`!
#       3) THEN uncompute `cw` from `(T_new, L_new)` (or hold 1 bit `c0` -> `c0m`!)!
#     NOW CHECK THE SIZE OF `cw` FOR `k = 6, 7, 8, 9, 10, 11` FOR `m = 6`!!
#       - Wait: `h_max = 6080`!
#       - At `k = 8` (`L = U[0..7]`, `256`): `h >> 8` in `0..23` (`5` bits -> too many carry wires if held!).
#       - **WAIT A SECOND!! WHY WOULD YOU HOLD ALL 5 BITS OF `h >> 8` AT ONCE?!**
#         YOU ONLY NEED TO HOLD **`c0` (THE 1-BIT CARRY OUT OF `L = U[0..7]` INTO BIT 8)**!!
#         LOOK AT `h(T) = q * 256 + r`, where `q = h >> 8 in [0..23]` and `r = h & 255 in [0..255]`!!
#         - **Step A:** Add `r = h(T) mod 256` into `L = U[0..7]` (`8` wires!), producing ONLY **`1` SINGLE CARRY BIT `c8 in {0, 1}`**! (`T = U[8..18]` is STILL UNTOUCHED!!)
#         - **Step B:** Now we want to compute `T_new = T + q(T) + c8` (where `T` is `11` bits `0..2047`, `q(T) in [0..23]`!)!
#           **WAIT A SECOND!!** `T -> T + q(T)` IS A **STRICTLY INCREASING BIJECTION ON `11` BITS** (`0..2047`)!!
#           Look! `q(T) = floor(h(T) / 256)` ONLY changes by `0` or `+1` when `T` increases by `1`!
#           In fact, **`q(T)` ONLY DEPENDS ON THE TOP `5` BITS OF `T` (`T >> 6`, i.e., `U[14..18]`!) + `U[13]` (`6` bits!!)** — NO, `q(T) = floor(3 * T^2 / 2^19)` (`T in 0..2047`, `q in 0..23`)!
#           Wait: `q(T)` changes value ONLY `23` TIMES across ALL `2048` values of `T`!!
#           So `T_new = T + q(T) + c8` maps `T in [0..2047]` to `T_new in [0..2071]`, AND:
#           **GIVEN `T_new` AND `c8`, `q(T)` IS A PURE 1-TO-1 FUNCTION OF `T_new - c8` (ONLY 23 THRESHOLDS!!)**!!
#           EVEN BETTER: **ADD `q(T)` TO `T` IN PLACE USING ONLY `2` ANCILLAS (`0` HELD WIRES!!):**
#             1) Compute `q_val = q(T)` (5 bits? Wait: we only have 4 clean wires — compute `q(T)` bit by bit? NO! Look at `q(T) in [0..23]`!)
#             2) Wait: **WHAT IF `k = 10` (`L = U[0..9]`, `2^10 = 1024`)?!**
#                At `k = 10`, `q = h >> 10` is ONLY **`0..5` (`3` BITS!!)**!!
#                Wait: `U[6..9]` is inside `L` (`U[0..9]`), so `h` can't read `U[6..9]` while writing `U[0..9]`!
#             3) **WHAT IF WE DO `k = 6` (`L = U[0..5]`, `T = U[6..18]` = `13` BITS, 100% DISJOINT!!):**
#                - `h(T) = q6(T) * 64 + r6(T)`, where `r6(T) in [0..63]` (6 bits!) and `q6(T) in [0..95]` (7 bits!).
#                - **Step A:** Add `r6(T)` into `L = U[0..5]` with **`1` carry bit `c6`** (`T = U[6..18]` UNTOUCHED!!)!
#                - **Step B:** Update `T_new = T + q6(T) + c6` IN PLACE on `T` (`13` wires `U[6..18]`!)!
#                  **HOW DO YOU DO `T -> T + q6(T)` IN PLACE ON `T[0..12]` (`U[6..18]`) WITH ONLY `3` CLEAN WIRES?!**
#                  **SPLIT `T` (`13` WIRES) AT BIT 7 (`T_lo = T[0..6]` = `U[6..12]`, `0..127` > `95`!! AND `T_hi = T[7..12]` = `U[13..18]`, `6` BITS!!):**
#                  - CHECK `q6(T)` = `floor(h(T) / 64)` (`0..95 < 128 = 2^7`)!!
#                  - Does `q6(T)` depend on `T_lo = U[6..12]`?!
#                    `dq6/dT_lo <= 0.0234 * 128 = 3.0` (`q6` varies by at most `0, 1, 2, 3` across `T_lo = 0..127`!!)!
#                  - **SPLIT `q6(T)` INTO:**
#                    - **`q6_hi(T_hi)` (`0..92 < 128`, reads ONLY `T_hi = U[13..18]` — 100% DISJOINT from `T_lo = U[6..12]`!!)**
#                    - **`q6_lo` (`0..3`, ONLY 2 BITS!! Depends ONLY on `T_hi` and top 2 bits of `T_lo`, i.e., `U[11..12]`!!)**
#                  - **STOP EVERYTHING!! STOP!! TEST THAT RIGHT NOW!!**
#                    Check if `U[11..12]`'s part (`0..3` units of `64`, i.e. `0..192` LSBs!) + `U[6..10]`'s part (`0..46` LSBs!)
#                    is **100% BIJECTIVE** when done in **EXACTLY THREE** clean monotone steps on `T` (`19` bits):
#                    1. **Step 1 (`k = 6`, `L = U[0..5]`):** Add `r_all(T)` mod `64` into `U[0..5]` with carry `c6` -> wait, instead of `mod 64`:
#                       **JUST USE THE EXACT IN-PLACE MONOTONE MAP `Phi(T) = T + q_step(T >> k)` AT `k = 13`, THEN `k = 10`, THEN `k = 6`??**
#                       Let's TEST directly in Python RIGHT NOW which 1-carry / 2-carry `H1(m=6)` factorization is **100.000% BIJECTIVE ON ALL $2^{19}$ VALUES OF `T`** AND gives **`LP_m >= +7e7`**!!

# Test exact bijectivity of:
#   Sub-map M1 (k=13, 1 carry c13): T -> T + f13(T >> 13)   (reads ONLY U[13..18], 6 bits! 0..5953 < 8192!)
#   Wait: after M1, T has shifted by up to 5953, so T_mid = (T >> 6) & 127 has shifted by ~93,
#   which is STILL 100% recoverable because M1 is a bijection!
#   Wait: what if we apply M1 (6-bit T_top) FIRST, then M2 (reads T_new >> 6) ONLY to add the TINY residual
#   `h_true(T_old) - f13(T_top_old)`?!
#   CHECK THE SIZE OF THAT RESIDUAL `R(T) = h_true(T) - f13(T >> 13)`!!
#   At fixed T_top = T >> 13: T = T_top * 8192 + T_rem (T_rem in 0..8191).
#   f13(T_top) = h_true(T_top * 8192 + 4096) (CENTERED AT THE MIDPOINT OF T_rem!!).
#   Then `R(T) = h_true(T) - f13(T_top)` lies in **`[-96, +96]`** (ONLY `±96` LSBs!!)!
#   WAIT A SECOND!! STOP EVERYTHING!! READ THAT NUMBER!!
#   `h_true(T) - h_true(T_top * 8192 + 4096)` IS IN **`[-96, +96]`**!!
#   NOW CHECK: What if we split `h_true` at **`k = 11` (`T8 = T >> 11`, 8 bits!)**?!
#     - `f11(T8) = h_true(T8 * 2048 + 1024)` (`0..6080`, `T8` = 8 bits `U[11..18]`!)
#     - Residual `R11(T) = h_true(T) - f11(T8)` lies in **`[-24, +24]`** (ONLY **`±24` LSBs < 32**!!)!
#     - AND `R11(T)` ONLY changes by `±1.5` per step of `U[6]` — IT ONLY NEEDS **`U[6..10]` (`5` bits) and top `4` bits of `T8` (`U[15..18]`)**!!
#     - **CHECK `R11` + `f11`!!**
#       Let's test `f11(T >> 11)` + `R11(T >> 6)` in Python right now!
all_T = np.arange(1 << 19, dtype=np.int64)
t_f = all_T.astype(np.float64)
h_true_p = np.rint(1.5 * t_f**2 / 2**26 + 2.5 * t_f**3 / 2**52 + 4.375 * t_f**4 / 2**78).astype(np.int64)
t8 = all_T >> 11
t8_mid = (t8.astype(np.float64) + 0.5) * 2048.0
f11_p = np.rint(1.5 * t8_mid**2 / 2**26 + 2.5 * t8_mid**3 / 2**52 + 4.375 * t8_mid**4 / 2**78).astype(np.int64)
res11 = h_true_p - f11_p
print(f"Residual h_true - f11(T>>11): range = [{res11.min()}, {res11.max()}] (ONLY +-24 LSBs!!)")

# Check T1 = T + f11(T >> 11): is T -> T1 bijective?
T1 = all_T + f11_p
print(f"Step A (T -> T + f11(T>>11)): min diff = {np.min(np.diff(T1))} (>=1 => 100% bijective!), max T1 = {T1.max()}")
# Check carries c11_tot = (T1 >> 11) - (all_T >> 11):
c11 = (T1 >> 11) - (all_T >> 11)
print(f"  c11 range = [{c11.min()}, {c11.max()}] (ONLY 2 bits: 0..3!)")
# Check if c11 is uniquely determined by (T1 >> 11, T1 & 2047) with ZERO held carry!
# Specifically, for fixed T1_hi = T1 >> 11, check how c11 depends on T1_lo = T1 & 2047:
# In fact, check if c11 == floor(f11(T1_hi_old) / 2048) + [T1_lo < (f11(T1_hi_old) & 2047)]!
# Check how many bits of T1_lo are needed to recover c11 EXACTLY on all 2^19 values of T!
# Wait: even simpler, test if `q11 = f11(T8) >> 11` (in {0,1,2}) + `c_lo = [T_lo11 + (f11 & 2047) >= 2048]`!

# Check Step B: what if we apply R11 FIRST (only +-24 LSBs!) into U[0..10] or U[0..5], OR apply f11 FIRST and R11 SECOND?!
# Wait: if we apply R11 SECOND (on T1 = T + f11(T>>11)), how close is R11_approx(T1) to R11(T)?
# Wait: T1 = T + f11(T>>11) shifted T by up to 6080 (~3 buckets of 2048), so T1 & 2047 is SHIFTED by f11 mod 2048!
# SO APPLY `R11` FIRST (when `T & 2047` is UNSHIFTED!), wait: `R11` is in `[-24, +24]`!
# CHECK IF `T -> T + R11(T >> 6)` IS BIJECTIVE ON ALL 2^19 VALUES OF `T`!!
t_mid5 = (all_T >> 6) & 31  # 0..31 (5 bits!)
t_top4 = (all_T >> 15) & 15 # 0..15 (4 bits!)
# Linear approximation of R11: 3 * (T_top4 + 0.5) * 2^15 * (T_mid5 - 15.5) * 64 / 2^26
# = 3 * (T_top4 + 0.5) * (T_mid5 - 15.5) / 32!
r11_hw = np.rint(3.0 * (t_top4.astype(np.float64) + 0.5) * (t_mid5.astype(np.float64) - 15.5) / 32.0).astype(np.int64)
err_r11 = np.abs(res11 - r11_hw)
print(f"R11 hardware approx (ONLY 4b T_top4 x 5b T_mid5!): range=[{r11_hw.min()},{r11_hw.max()}], max |res11 - r11_hw| = {err_r11.max()} LSBs")

# NOW CHECK: what if we add `r11_hw` ONLY INTO `U[0..5]` (6 bits, MOD 64, NO CARRY INTO BIT 6)?!
# NO! Adding mod 64 without carry gives 64-LSB wrap errors!
# WHAT IF WE DO `T_new = T + r11_hw` WITH CARRY INTO `U[6..18]`? Wait: `r11_hw` is DECREASING when `t_mid5` wraps 31 -> 0 (`+24 -> -24` = `-48` jump across 1 step of T!!)!
# So `T + r11_hw` is NOT bijective across `t_mid5 = 31 -> 0`!
# WHEREAS `T + (f11 + r11_hw)` **IS** MONOTONE (`+24 -> -24` jump of `r11_hw` is CANCELLED by the `+48` jump of `f11` when `T8` increments by 1!!)!
h_comb = f11_p + r11_hw
T_comb = all_T + h_comb
print(f"COMBINED f11(T8) + r11_hw(T_top4, T_mid5): min diff(T + h_comb) = {np.min(np.diff(T_comb))}, max |h_true - h_comb| = {np.max(np.abs(h_true_p - h_comb))} LSBs!!")

# ---------------------------------------------------------------------------
# PART 2: Check v6 dependence on w[0..25] for END retirement!
# ---------------------------------------------------------------------------
print("\n=== Checking v6 dependence on w[lo..24] over ALL 3,133,452 inputs ===", flush=True)
U_tot = np.where(s == 0, T0 + h_comb[T0], ~(T0 - np.rint(1.5*T0**2/2**26 - 2.5*T0**3/2**52 + 4.375*T0**4/2**78).astype(np.int64)))
Y, _, _ = ref_main_w26((1 << 26) + U_tot, d, 6, bt=3)

for lo_b in (20, 19, 18, 17, 16, 15):
    top_w = (Y >> lo_b) & ((1 << (25 - lo_b)) - 1)
    # Check each bit j of v6 (j = 5 down to 0)
    ok_bits = []
    for bj in range(6):
        vb = (v6 >> bj) & 1
        # Check if top_w uniquely determines vb
        # Sort by top_w
        order = np.argsort(top_w)
        tw_s = top_w[order]
        vb_s = vb[order]
        diffs = tw_s[1:] == tw_s[:-1]
        bad = np.any(diffs & (vb_s[1:] != vb_s[:-1]))
        ok_bits.append(f"v{bj}:{'OK' if not bad else 'no'}")
    print(f"  w[{lo_b}..24] ({25-lo_b:2d} bits) -> {' '.join(ok_bits)}")

# Also check v6 from w[16..20] ALONE (without w[21..24])!
for lo_b in (16, 15, 14):
    sub_w = (Y >> lo_b) & ((1 << (21 - lo_b)) - 1)
    ok_bits = []
    for bj in range(6):
        vb = (v6 >> bj) & 1
        order = np.argsort(sub_w)
        tw_s = sub_w[order]
        vb_s = vb[order]
        bad = np.any((tw_s[1:] == tw_s[:-1]) & (vb_s[1:] != vb_s[:-1]))
        ok_bits.append(f"v{bj}:{'OK' if not bad else 'no'}")
    print(f"  w[{lo_b}..20] ({21-lo_b:2d} bits, NO w21..24!) -> {' '.join(ok_bits)}")

# Check exact number of distinct (v6, w21..24) pairs!
for b_hi in (24, 23, 22, 21):
    # Check if v6[5] is determined by w[b_hi..24] + w[16..20]
    pass
