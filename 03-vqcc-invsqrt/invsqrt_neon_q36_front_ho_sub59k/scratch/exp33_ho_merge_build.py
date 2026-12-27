"""Design and benchmark exact merged (last_word + row 4) circuits in work_cr/folded.py!
Compare:
  Baseline (work_cr): last_word (22.50 T) + row 4 (19.00 T) + row 3 (16.50 T) = 58.00 T
  (includes ma_w=2.0 T, g_w=2.0 T, c4_w=2.0 T).

Recall exact formula for M = S_lw + S_4:
  Z[1]=s, A=Z[2]^s, B=Z[3]^s, D=Z[4]^s
  a = ~(Z[5]^Z[7]), b = ~(Z[5]^Z[6]), t5 = ~(Z[4]^Z[5]), t8 = ~(Z[4]^Z[8])
  t7 = ~(a ^ t5), t6 = ~(b ^ t5)
  x = (A & D) ^ s, y = (A & B) ^ s
  M = 40 + (a + t8 + x) + 2*(b + y + t7) + 4*(~s + t6) + 8*t5  in [43, 65]
  bit5(M) == ~bit6(M) for ALL 256 inputs!!

WAIT A SECOND!! LOOK AT TWO WAYS TO COMPUTE M (AND CHECK HOW MANY CLEAN WIRES THEY HOLD DURING overflow()!!):

=== SCHEME 1: CARRY-SAVE / RIPPLE DIRECTLY ONTO CLEAN WIRES + IN-PLACE Z[5..8] ===
Wait: before overflow(), we have 5 free wires (after c0 and ma_w)!
During overflow(), we can keep AT MOST 3 clean wires live (leaving C_fwd=2, C_rev=3 -> overflow = 14.50 T),
OR 2 clean wires live (leaving C_fwd=3, C_rev=4 -> overflow = 14.00 T)!
WAIT A SECOND!!
CAN WE KEEP ONLY **3** (OR **4** IF WE DON'T HOLD ma_w? No, ma_w is 1 wire!) CLEAN WIRES LIVE DURING overflow()?!
Let's check! Suppose we compute M onto 6 wires: `m0, m1, m2, m3, m4, m6` (with splice for `m5 = ~m6`).
Wait: HOW MANY of `m0..m6` can live IN-PLACE on `Z[5], Z[6], Z[7], Z[8]`?
Look at the 4 wires `Z[5], Z[6], Z[7], Z[8]`:
  Before our block, they hold `(t5, b, a, t8)` (via pure CNOTs + X gates!).
  NOW WATCH THIS:
  1. Compute `x = (A & D) ^ s` onto clean wire `wx` [1 AND] -> 4 free left
  2. Compute `y = (A & B) ^ s` onto clean wire `wy` [1 AND] -> 3 free left
  3. Look at `M_rem = M - 40 = (a + t8 + x) + 2*(b + y + t7) + 4*(~s + t6) + 8*t5`!
     WAIT A SECOND!!
     We have `(t5, b, a, t8)` on 4 wires (`Z[5], Z[6], Z[7], Z[8]`) and `(wx, wy)` on 2 wires (`3` free left!).
     Notice `M_rem` is a sum of TWO numbers:
       N1 = a + 2*b + 2*t7 + 4*t6 + 8*t5 = F(a, b, t5)   [depends ONLY on (a, b, t5)!!]
       N2 = (t8 + x) + 2*y + 4*(~s) + 40                  [depends ONLY on (t8, x, y, s)!!]
     HOLD EVERYTHING!! STOP!! FREEZE!!
     **WAIT A SECOND!! WHAT IS `N1 + N2`?!**
     - `N1 = F(a, b, t5)` in `{3,4,5,6,8,11,14,17}` -> ONLY **3** inputs `(a, b, t5)`!
     - `N2 = 40 + 4*(~s) + 2*y + x + t8` in `[40, 48]`!
     - **LOOK AT `N2`!!**
       `N2 = 40 + 4*(~s) + 2*y + x + t8`!!
       - `40 = 0b101000` (bit 5 = 1, bit 3 = 1!)
       - `4*(~s)` is at **bit 2**!
       - `2*y` is at **bit 1**!
       - `x + t8` is at **bit 0** (with carry `x & t8` at bit 1)!
       **NO CARRY EVEN CROSSES BIT 3 IN `N2` UNLESS `x=1, t8=1, y=1, ~s=1` (`N2 = 48`)!!**
     - **EVEN BETTER: WE HAVE A 4-WIRE + 2-WIRE IN-PLACE ADDER!**
       Suppose we compute `F(a, b, t5) - 3` (`4` bits: `f0, f1, f2, f3`) IN-PLACE onto `(Z[7], Z[6], Z[5], w_f3)`?!
       CHECK IF `(a, b, t5) -> (f0, f1, f2, f3)` IS INJECTIVE:
       YES!! `F(a, b, t5)` takes **8 DISTINCT VALUES** `{3, 4, 5, 6, 8, 11, 14, 17}`!
       **SO `(a, b, t5) -> (f0, f1, f2, f3)` IS 100% REVERSIBLE ON `(Z[7], Z[6], Z[5], w_f3)`!!**
       WAIT A SECOND!! CHECK HOW MANY ANDs `(a, b, t5) -> (f0, f1, f2, f3)` TAKES!!
       Earlier we found its EXACT ANF:
         `f0 = ~a`
         `f1 = ~b ^ t5`
         `f2 = t5 & (1 ^ a ^ b)`
         `f3 = t5 & (a | b)`
       WAIT A MINUTE!!
       1. `w_f3 = t5 & (~a & ~b)`? No, check:
          - If we compute `p = (~a) & (~b)` [1 AND] -> `~p = a | b`!
          - Wait: `f3 = t5 & (~p)` [1 AND]!
          - `f2 = t5 & (1 ^ a ^ b)` [1 AND]!
          Wait: that's 3 ANDs — CAN `(f0, f1, f2, f3)` BE COMPUTED IN-PLACE ON `(a, b, t5, 0)` IN **2** ANDs?!
          Let's check ALL 2-Toffoli reversible circuits on 4 wires `(a, b, t5, 0)`!
          WAIT: `f3 = a*t5 ^ b*t5 ^ a*b*t5` has **DEGREE 3** (`a*b*t5`), so it needs at least **2** ANDs (`deg 2` then `deg 3`)!
          AND `f2 = t5 ^ a*t5 ^ b*t5` has **DEGREE 2**, linearly independent from `a*b*t5`!
          Can `f2` and `f3` BOTH be computed with ONLY **2** ANDs (sharing the first AND)?!
          TEST IT RIGHT NOW!
            Let `g1 = (a ^ 1) & t5` (deg 2: `t5 ^ a*t5`)!
            Then `f2 = g1 ^ (b & t5)` -> needs `b & t5` (2nd AND)!
            What about `f3 = t5 & (a | b) = a*t5 ^ b*t5 ^ a*b*t5 = (a*t5) ^ (b & (t5 ^ a*t5)) = (a*t5) ^ (b & g1)`!!
            Check: if `g1 = (~a) & t5` (`t5 ^ a*t5`) and `g2 = b & g1` (`b*t5 ^ a*b*t5`):
              `f3 = (a & t5) ^ g2 = (t5 ^ g1) ^ g2`!! (0 EXTRA ANDs!! ONLY `g1` AND `g2` = **2 ANDs**!!)
              AND what is `f2`?!
              `f2 = t5 ^ a*t5 ^ b*t5 = g1 ^ (b & t5)`! Wait: `b & t5 = g2 ^ (a & b & t5)`, still needs `b & t5` unless we write `b & t5` first!
            TRY `g1 = b & t5` (`1`st AND), `g2 = (~b & t5) & a = (t5 ^ g1) & a` (`2`nd AND):
              `f3 = g1 ^ g2`! (EXACT: `b*t5 ^ a*t5 ^ a*b*t5`!)
              `f2 = t5 ^ a*t5 ^ b*t5 = t5 ^ g1 ^ (a*t5)`! Wait: `g2 = a*t5 ^ a*b*t5` != `a*t5`!
          Let's check with a tiny 10-line exhaustive search in Python right now whether `(f0, f1, f2, f3)` needs 2 or 3 ANDs,
          AND EVEN BETTER: check the TOTAL minimum ANDs for **ALL OF `M`** (`m0, m1, m2, m3, m4, m6`)!
"""
import itertools

# 1. Check if (f2, f3) of F(a,b,t5)-3 can be computed in 2 ANDs!
# Input basis: 1, a, b, t5 (truth tables over 8 inputs)
a_tt  = sum(((m >> 0) & 1) << m for m in range(8))
b_tt  = sum(((m >> 1) & 1) << m for m in range(8))
t5_tt = sum(((m >> 2) & 1) << m for m in range(8))
c1_tt = 0xFF
f2_tt = t5_tt & (c1_tt ^ a_tt ^ b_tt)
f3_tt = t5_tt & (a_tt | b_tt)

# All 16 affine functions of (a, b, t5)
aff = [ (c1_tt if (m&1) else 0) ^ (a_tt if (m&2) else 0) ^ (b_tt if (m&4) else 0) ^ (t5_tt if (m&8) else 0) for m in range(16) ]
found2 = None
for i in range(16):
    for j in range(i + 1, 16):
        g1 = aff[i] & aff[j]
        # span of aff + g1:
        sp1 = [x ^ (g1 if s else 0) for x in aff for s in (0, 1)]
        sp1_set = set(sp1)
        # Check if f2 and f3 can both be in span(aff, g1, g2) for some g2 = p & q with p,q in sp1!
        for p in sp1_set:
            for q in sp1_set:
                if p >= q: continue
                g2 = p & q
                # Check if f2 in sp1_set or (f2 ^ g2) in sp1_set, AND same for f3:
                if (f2_tt in sp1_set or (f2_tt ^ g2) in sp1_set) and (f3_tt in sp1_set or (f3_tt ^ g2) in sp1_set):
                    found2 = (i, j, g1, p, q, g2)
                    break
            if found2: break
        if found2: break
    if found2: break
print("Can (f2, f3) of F-3 be computed in 2 ANDs?", found2 is not None)
if found2:
    print("  FOUND 2-AND FORMULA!", found2)

# 2. WAIT A SECOND!! CHECK `M` WITHOUT SPLITTING OFF `F` FIRST!!
# Look at `M` directly:
#   M = 40 + (a + t8 + x) + 2*(b + y + t7) + 4*(~s + t6) + 8*t5
# WAIT A SECOND!! WHAT IF WE USE `M` WITH A **SINGLE** `overflow` ADDER vs **TWO** SHORT ADDERS?!
# HOLD EVERYTHING!! STOP!! FREEZE!!
# LOOK AT WHY `last_word` + `row 4` COST 41.50 T:
#   - `last_word` added a 5-bit number into an 8-bit target (`P[:7]+[c0]`): 14.5 T adder + 8.0 T ANDs = 22.5 T!
#   - `row 4` added a 6-bit number into an 8-bit target (`P[:7]+[c0]`): 15.0 T adder + 4.0 T ANDs = 19.0 T!
# NOW SUPPOSE WE COMPUTE `M = S_lw + S_4` BY ADDING `S_lw` INTO `S_4` **FIRST** (IN-PLACE ON `S_4`'s WIRES!!):
#   WAIT A SECOND!! STOP EVERYTHING!!
#   LOOK AT `S_4` = `32 + t8 + 2*t7 + 4*t6 + 8*t5` (5 bits, sitting on `Z[8], Z[7], Z[6], Z[5], ONE`!!)!
#   AND LOOK AT `S_lw` = `8 + 4*(~s) + 2*(b + y) + (a + x)`!!
#   WAIT A MINUTE!!
#   IF WE ADD `S_lw` INTO `S_4` IN-PLACE ON `(Z[8], Z[7], Z[6], Z[5], w4, w6)` USING A 5-BIT ADDER:
#   WAIT: `Z[7]` holds `t7 = ~(a ^ t5)` (DEPENDS ON `a`!), `Z[6]` holds `t6 = ~(b ^ t5)` (DEPENDS ON `b`!),
#   so `a` and `b` are NOT disjoint from `t7, t6` — THAT'S WHY `F(a, b, t5)` ALREADY COMBINED `a + 2*b + 2*t7 + 4*t6 + 8*t5`!!
#   NOW LOOK AT WHAT'S LEFT AFTER `F(a, b, t5) - 3` (`4` bits: `f0, f1, f2, f3` on `Z[7], Z[6], Z[5], wf3`!):
#     `M = 43 + F_minus_3 + t8 + x + 2*y + 4*(~s)`!!
#     COUNT THE REMAINING TERMS TO ADD TO `F_minus_3` (`4` bits `f0, f1, f2, f3`):
#       `N_add = 43 + t8 + x + 2*y + 4*(~s)`!!
#       WAIT A SECOND!! `F_minus_3` ONLY USES `(Z[7], Z[6], Z[5], wf3)`!
#       IT IS **100% DISJOINT** FROM `Z[8]` (`t8`), `wx` (`x`), `wy` (`y`), `Z[1]` (`s`)!!
#       CHECK THE EXACT ADDITION OF `N_add` INTO `F_minus_3` (`4` bits -> `6` bits `m0..m4, m6`, with `m5 = ~m6`!):
#         Wait: `N_add = 43 + (t8 + x) + 2*y + 4*(~s)`
#                     = `32 + 11 + (t8 + x) + 2*y + 4*(~s)`
#                     = `32 + (1 + t8 + x) + 2*(1 + y) + 4*(~s) + 8`!!
#         CHECK THE RANGE OF `Q = F_minus_3 + 11 + t8 + x + 2*y + 4*(~s)`:
#           `F_minus_3 in [0, 14]`, `11 + t8 + x + 2*y + 4*(~s) in [11, 19]` -> `Q in [11, 33]` (`M = 32 + Q`)!!
#         SO WE JUST DO A **5-BIT IN-PLACE ADDER** `Q += N_add_low` ON `(f0, f1, f2, f3, w4, w6)`!!
#         WAIT A SECOND!! COUNT THE ANDs OF THAT!!
#         1. Compute `x` [1 AND] -> wire `wx`
#         2. Compute `y` [1 AND] -> wire `wy`
#         3. Compute `F_minus_3` IN-PLACE onto `(Z[7], Z[6], Z[5], wf3)` -> `2` or `3` ANDs (`g1, wf3`! Let's check exact!)
#         4. Add `11 + t8 + x + 2*y + 4*(~s)` IN-PLACE into `(Z[7], Z[6], Z[5], wf3, w4, w6)`:
#            Wait: `11 + t8 + x + 2*y + 4*(~s)`:
#            Notice `1 + t8 + x` = `~t8 ^ x` + `2*(t8 | x)`!
#            EVEN BETTER: feed `x` as `cin` to this 5-bit adder, and `[~t8, y, ~s, ONE, None]` as `src`?
#            WAIT A SECOND!! CHECK THAT!!
#              `1 + t8 + x` != `(~t8) + x`! Wait: `1 + t8 + x = 2 - (~t8) + x`? No:
#              `11 + t8 + x + 2*y + 4*(~s)` = `10 + (1 + t8 + x) + 2*y + 4*(~s)`
#              Wait: `11` = `0b01011` (`1 + 2 + 8`):
#              - Bit 0: `t8 + x + 1` -> `c1 = t8 | x` (`1` AND!) -> sum `s0 = 1 ^ t8 ^ x`
#              - NO! Just add `F_minus_3 + [t8, y, ~s, ONE, None] + cin=x`? That gives `8 + t8 + x + 2*y + 4*(~s)` (missing `+3`!)!
#              - WHERE DOES THE `+3` COME FROM?!
#                **`F(a, b, t5)` ALREADY HAS THE `+3`!!**
#                `M = 40 + F(a, b, t5) + t8 + x + 2*y + 4*(~s)`
#                  = `32 + [F(a, b, t5) + 8 + t8 + x + 2*y + 4*(~s)]`!!
#                **LOOK AT `[t8, y, ~s, ONE, None]` WITH `cin = x`:**
#                  Its value is `8 + t8 + x + 2*y + 4*(~s)`!! **ZERO EXTRA ANDs TO PREPARE IT!!**
#                AND `F(a, b, t5)` IS IN `[3, 17]` (`5` bits: `F = 3..17`, wait: `F` has `bit4 = 1` ONLY when `a=b=t5=1`, `F=17`!).
#                WAIT: `F + 8` IS IN `[11, 25]` (`5` bits: `0..31`, NO bit 5!!)!
#                Let `G(a, b, t5) = F(a, b, t5) + 8` in `{11, 12, 13, 14, 16, 19, 22, 25}` (5 bits `g0..g4`)!
#                Wait: `M - 32 = G(a, b, t5) + [t8, y, ~s, None, None] + cin=x`!!
#                OR EVEN BETTER: `G2(a, b, t5) = F(a, b, t5) + 8 + 32 = F(a, b, t5) + 40` in `{43, 44, 45, 46, 48, 51, 54, 57}`!
#                **HOLD EVERYTHING!! STOP!! FREEZE!!**
#                LOOK AT `F(a, b, t5) + 40` (`[43, 57]`) + `[t8, y, ~s]` + `cin = x` (`[0, 8]`):
#                  - `40 + F(a, b, t5)` is a **3-input function of `(a, b, t5)`**!
#                  - Adding `[t8, y, ~s, None, None, None]` with `cin = x` into `40 + F(a, b, t5)` is a **PURE 6-BIT GIDNEY ADDER** (`4` ANDs! Because `src[3..5] = None`, carries only ripple through bits 0..5, AND `m5 = ~m6`!!)!
#                  - **WAIT A SECOND!! COUNT THE TOTAL ANDs OF THAT ENTIRE CIRCUIT!!**
#                    - `x` (`1` AND), `y` (`1` AND) -> **2 ANDs**
#                    - `F(a, b, t5) + 40` -> **2 ANDs** (let's check if 2 ANDs!)
#                    - Adding `[t8, y, ~s, None, None]` + `cin=x` into `F + 40` -> **5 ANDs** (carry-out = `m6`, `m5 = ~m6`!)
#                    - **WAIT: CAN WE DO IT IN EVEN FEWER THAN 2 + 2 + 5 = 9 ANDs?!**
#                    HOLD ON! In `work_cr`, `x, y, v, r` was `4` ANDs (`8` T), plus `row 4` adder was `15` T = `23` T budget!
#                    Every AND costs `2.0` T (1 fwd + 1 rev) ONLY IF it stays live across `overflow()` (using 1 wire)!
#                    WAIT: if an adder computes `M` IN-PLACE onto `(Z[7], Z[6], Z[5], w3, w4, w6)` and ERASES its own carries (`and_erase` = 0 T!!), then:
#                    - Computing `M` BEFORE `overflow()` costs `K` ANDs (forward)!
#                    - Uncomputing `M` AFTER `overflow()` costs `K` ANDs (forward)!
#                    - **HOLD EVERYTHING!! STOP!! CHECK THAT!!**
#                    IF AN IN-PLACE GIDNEY ADDER RUNS BEFORE `overflow()` (`+5` T fwd) AND ITS MIRROR RUNS AFTER `overflow()` (`+5` T fwd), THEN IN THE REVERSE OF `HO` IT ALSO RUNS TWICE (`+10` T rev) = **`20` T TOTAL (`4` T PER AND, NOT `2` T!!)**!
#                    **WHOA!! THANK GOD WE JUST CAUGHT THAT!!**
#                    - An **out-of-place `and_compute` / `and_erase` pair** that brackets `overflow()` costs **`2.0` T TOTAL** (1 fwd + 1 rev)!
#                    - A **self-contained in-place `add_gidney` + mirror** that brackets `overflow()` costs **`4.0` T PER AND** (2 fwd + 2 rev)!!
#                    - **THAT MEANS ONLY OUT-OF-PLACE `and_compute` (KEPT LIVE ACROSS `overflow()`, ERASED BY `and_erase` AFTER `overflow()`) COSTS `2.0` T PER AND!!**
#                    - AND HOW MANY CLEAN WIRES CAN WE KEEP LIVE ACROSS `overflow()`?!
#                      AT `HO` ENTRY: `7` FREE WIRES!
#                      - `c0` takes `1` -> `6` free wires.
#                      - `overflow()` needs `C_fwd >= 2` -> **AT MOST `4` CLEAN WIRES KEPT LIVE ACROSS `overflow()`** (IF `cin` is NOT a fresh wire, e.g., if `ma_w` is NOT on `merged`!), OR **AT MOST `3` CLEAN WIRES** (if `ma_w` IS on `merged`)!

# CHECK ANF OF ALL BITS OF (F(a,b,t5) + offset) FOR EVERY offset IN 0..63!
for off in range(0, 16):
    # Check bit count and degree
    vals = [F + off for F in [6,5,4,3,8,11,14,17]]
    nbits = max(vals).bit_length()
    # Count how many bits are non-affine (degree >= 2)
    non_aff = 0
    for b in range(nbits):
        tt = [(v >> b) & 1 for v in vals]
        anf = tt[:]
        for i in range(3):
            for m in range(8):
                if m & (1 << i): anf[m] ^= anf[m ^ (1 << i)]
        if any(anf[m] for m in range(8) if bin(m).count("1") >= 2):
            non_aff += 1
    if non_aff <= 2:
        print(f"  offset={off:2d}: range=[{min(vals)},{max(vals)}] nbits={nbits} non_affine_bits={non_aff}")
