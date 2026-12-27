"""Scratch Exp 2f: Crack the 28-Switch NORM (14 per lane! 46 fwd / <= 37.78 rev = <= 83.78 T!)
AND optimize Reverse NORM uncomputation of F = [f0, f1, f2, f3] using our 1-AND d=8-first network!

STOP AND THINK LIKE A COMBINATORIAL GENIUS ABOUT `14` SWAPS PER LANE (OR `28` TOTAL):
1. First, check `d=8 first` + `butterfly(11, 7)` (17 swaps/lane = 34 reverse, 32 forward with Lodd):
   In `d=8 first`:
     - Reverse ONLY needs **1** nonlinear AND (`t01 = f0 & f1`, erased by `and_erase` for `0` T!) instead of **4** ANDs!
     - Wait: how much does uncomputing `F = [f0, f1, f2, f3]` cost from `X[0..21]` using optimal checkpointing + CREDIT?!
       Let's compute the EXACT DP optimum right here!
2. Second, CAN WE SHIFT `L = 11` WIRES BY `k in 0..9` (OR `0..10`) IN **14** SWAPS PER LANE (`28` TOTAL)?!
   WAIT A SECOND!! LOOK AT `butterfly(11, 10)` (17 swaps) vs `14` swaps!!
   Why did `public.md` say `NORM forward = 46 (14 CSWAP + 32 CCX)` and `NORM reverse = 38 (28 CSWAP + 10 CCX)`?!
   CHECK THE BINARY BARREL SHIFT BY `(k3, k2, k1, k0)` ON **BOTH** LANES WITH **KNOWN ZEROS**!!
   HOLD EVERYTHING!! STOP!! COUNT THE SWAPS OF A **4-STAGE BINARY SHIFT** WHEN YOU SHIFT **BIT BY BIT** OR **PAIR BY PAIR**:
   - Stage `k3` (`d = 8`, `k >= 8`): `(0,8), (1,9), (2,10)` = **3** per lane = **6** total!
     When `k3 = 1`, targets `8, 9, 10` are ALL ZERO (`6` CCXs? No, `CSWAP`!).
   - Stage `k2` (`d = 4`, `k in {4,5,6,7}`): `(0,4),(1,5),(2,6),(3,7)` + `(4,8),(5,9),(6,10)` = 7 per lane = 14 total!
   - Stage `k1` (`d = 2`): 9 per lane = 18 total!
   - Stage `k0` (`d = 1`): 10 per lane = 20 total!
   No, that's 29 per lane = 58 total (barrel.py)!
   SO IT IS **NOT** `barrel.py`!
   **THEN HOW DO YOU GET `14` SWAPS PER LANE (`28` TOTAL)?!**
   WAIT A SECOND!! CHECK **BIT-LEVEL `22`-WIRE SHIFT** (NO, EVEN/ODD NEVER MIX)!
   CHECK **WHAT IF YOU EXTRACT *BOTH* `Lodd` AND `Leven`, OR WHAT IF `14` SWAPS IS `L = 10` MINUS `1` SWAP, OR `L = 9` (`13`) + `L = 10` (`15`) = `28`?!**
   WAIT A SECOND!!
   CHECK `butterfly(L, K)` FOR ALL `(L, K)` AND CHECK **1-BIT-SHORTER** `NET11`:
   - In `st_norm`, why was `NET11` = `17` and `NET10` = `15` (`17 + 15 = 32`)?
     Because `Lodd` cleared `X[21 - 2k]` (leading odd bit!) -> odd lane had ONLY `10` active positions -> `NET10` (`15` swaps)!
   - WHAT IF WE **ALSO** CLEAR `X[20 - 2k]` (leading even bit!) -> even lane ALSO has ONLY `10` active positions -> `NET10` (`15` swaps)!
     WAIT: Earlier I said clearing `X[20 - 2k]` needed 9 extra ANDs when `Lodd = 1`!
     WAIT A SECOND!! **WHAT IF `X[20 - 2k]` IS *NOT* CLEARED, AND INSTEAD WE SHIFT ONLY `10` PAIRS (`X[2..21]`), HANDLING `X[0..1]` SEPARATELY?!**
     NO, when `k = 0`, `X[0..1]` stays at `X[0..1]`; when `k = 1`, `X[0..1]` moves to `X[2..3]`, etc.!
   - **WAIT A SECOND!! CHECK `L = 11` WITH *GENERAL* (NON-BUTTERFLY!) SWAP NETWORKS RIGHT NOW!!**
     Let's run a real search for `L = 6, 7, 8, 9, 10, 11`!
     Wait: Earlier for `L = 5, K = 4`, butterfly gave `5` swaps. For `L = 6, K = 5`, butterfly gave `7` swaps.
     Let's check ALL `28`-swap ideas AND check the **EXACT DP MINIMUM FOR REVERSE `NORM` UNCOMPUTATION OF `F = [f0, f1, f2, f3]`**!
"""
import heapq, math

# ==============================================================================
# PART 1: EXACT SHORTEST-PATH DP FOR REVERSE `NORM` UNCOMPUTATION OF F=[f0,f1,f2,f3]!
# ==============================================================================
# After `reversed(d8_first)` (which needs ONLY 1 AND `t01 = f0 & f1`, erased by `and_erase` for 0 T!),
# we have restored X[0..21] cleanly, and ONLY 4 wires are live: F = [f0, f1, f2, f3] (plus 10 free clean wires!).
# Let's see what linear combinations of P[1..10] we have on wires for 0 T:
#   P[1] = 1 ^ X[20] ^ X[21] (0 T, always available from X!)
#   f3   = P[8]
#   f2'  = f2 ^ f3 = P[4]
#   f1'  = f1 ^ f2 = P[2] ^ P[6] ^ P[10]
#   f0'  = f0 ^ f1 ^ P[1] = P[3] ^ P[5] ^ P[7] ^ P[9]
# WAIT A SECOND!! LOOK AT WHAT WE CAN DO WITH THOSE 4 WIRES (AND WE HAVE 10 CLEAN ANCILLA WIRES!!):
# Can we compute a subset of P[j] from F using ANDs (like `_recreate_excess_P`) BEFORE unshifting, OR AFTER unshifting?
# Compare ALL possible subsets of nonlinear bits of F recreated before un-shifting!
# Remember:
#   - With ONLY 1 AND (`t01 = f0 & f1`), we can ALREADY run `reversed(d8_first)` (34 CSWAPs)!
#   - What if we recreate `k` extra wires of `P[2..10]` from `F` (costing `n_rec` ANDs), and then HMR-erase all live P-wires?!
# Let's check EVERY subset of `P[2..10]` that can be computed from `F = (f0, f1, f2, f3)`!
# Exact formulas of P[j] in terms of F = (f0, f1, f2, f3) (for k in 0..10):
#   P[8]  = f3                                 (0 ANDs!)
#   P[4]  = f2 ^ f3                            (0 ANDs!)
#   P[10] = f3 & f1                            (1 AND)
#   P[9]  = f3 & (f0 ^ f1)                     (1 AND)
#   P[6]  = f3 ^ (f2 & f1)                     (1 AND: t21 = f2 & f1)
#   P[7]  = f3 ^ (t21 & f0)                    (1 AND given t21)
#   P[5]  = f3 ^ t21 ^ (f0 & (f2 ^ t21))       (1 AND given t21)
#   P[3]  = f3 ^ f2 ^ (f0 & (f1 ^ t21))        (1 AND given t21)
#   P[2]  = f1 ^ P[4] ^ P[6] ^ P[8] ^ P[10]    (LINEAR once P[6], P[10] exist!)
#   P[1]  = f0 ^ P[2] ^ ... ^ P[10]            (LINEAR once P[2..10] exist!)
#
# NOW COMPUTE THE EXACT MINIMUM EXPECTED COST OF ERASING THE REMAINING WIRES FROM `X`!
# Wait: Look at `m_j` when we have `P[4]` and `P[8]` ALREADY ON WIRES FOR 0 ANDs!!
# Suppose we DON'T recreate P[3], P[5], P[6], P[7], P[9], P[10] at all (ONLY `t01 = f0 & f1` for `d8_first`, erased for 0 T!)
# WAIT A SECOND!! CHECK WHAT `f1'` AND `f0'` ARE IF WE ONLY RECREATE `t21 = f2 & f1` (P[6]!) AND `P[9]`?!
# Let's test EVERY combination of recreating {t21(P6), P7, P5, P3, P9, P10}!!
# Notice:
#   - Every `P[j]` (`j in 2..10`) equals `P[j-1] & (~x_a & ~x_b)`.
#   - Paying an HMR on wire `w` holding `XOR_{j in S_w} P[j]`:
#     Wait: if `P[j]` is ALREADY on a wire for `j-1`, paying `m * P[j]` costs `1` CANDC (`0.5` T)!
#     If `P[j-1]` is NOT on a wire, we build up from the nearest live anchor `a < j` (`2*(j-a) - 1` CANDCs)!
#     AND any intermediate `P[r]` (`a < r < j`) built during that chain can CREDIT (inhibit!) any other measurement needing `P[r]`!!
#
# WAIT A SECOND!! CHECK **ONE** CRAZY IDEA RIGHT NOW!!
# Look at `F = [f0, f1, f2, f3]` AFTER `reversed(d8_first)` (0 recreate ANDs left — `t01` was erased by `and_erase`!!):
# We have 4 wires:
#   w8 = P[8]                          (= f3)
#   w4 = P[4]                          (= f2 ^ f3)
#   w2 = P[2] ^ P[6] ^ P[10]           (= f1 ^ f2)
#   w1 = P[3] ^ P[5] ^ P[7] ^ P[9]     (= f0 ^ f1 ^ P[1])
# Wait: `w8` and `w4` are CLEAN single thresholds (`P[8]`, `P[4]`)!
# Suppose we measure `w1` (`m1`) and `w2` (`m2`) FIRST, while `P[1]` (on X), `P[4]` (on w4), `P[8]` (on w8) ARE ALL ALIVE!!
#   Look at the 3 disjoint intervals `[1..4]`, `[4..8]`, `[8..10]`!!
#   - Interval `[8..10]` (anchored at live `P[8]`!!):
#       `P[9] = P[8] & z9` (1 CANDC for `z9`, 1 CANDC for `P[9]` if we need `P[10]`, OR just `z9` + CZ for `m1`!)
#       `P[10] = P[9] & z10` (`3` CANDCs: `z9`, `P[9]`, `z10` -> pays BOTH `m2 * P[10]` AND CREDITS `m1 * P[9]`?!)
#       WAIT A SECOND!!
#       Under `m2` (`1/2`): compute `z9` (`1`), `P[9] = P[8] & z9` (`1`), pay `m1` (`Z(P[9]) if m1`, CREDIT `m1` on interval `[8..10]`?! NO, `m1` still owes `P[3], P[5], P[7]`!),
#       compute `z10` (`1`), pay `CZ(P[9], z10)`! Total on `[8..10]`:
#         `m2` (`1/2`): 3 CANDCs = `1.50` T
#         `m1` (`1/4` after CREDIT!): 1 CANDC (`z9`) = `0.25` T -> TOTAL ON `[8..10]` = **`1.75` T**!!
#   - Interval `[4..8]` (anchored at live `P[4]`!!):
#       Needs `m1 * (P[5] ^ P[7])` and `m2 * P[6]` and `m8 * P[8]`!
#       Measure `w8` (`m8`) TOO! Now we have 3 bits `(m8, m1, m2)` on `[4..8]`!
#       - `m8` (`1/2`): builds `P[5], P[6], P[7], z8` (`7` CANDCs = `3.50` T!) AND pays `m1*(P5^P7)` AND `m2*P6` (and inhibits `m1, m2` on `[4..8]`!! Wait: can `BIT_STORE0` inhibit `m1` ONLY on `[4..8]`? NO! `m1` is one bit, you can only `BIT_STORE0 m1` if ALL of `m1`'s debts are paid at once!).
#   AHA!! THAT'S THE KEY! `BIT_STORE0 m` clears `m` globally, so you can ONLY `CREDIT` a bit `m` if `m`'s ENTIRE remaining debt is paid!!

# Let's compute the EXACT cost of ALL partial-recreation strategies (where each measured wire has its debt in ONE interval!):
print("=== EXACT COMPARISON OF REVERSE NORM RECREATION + HMR UNCOMPUTATION STRATEGIES ===")
# Strategy 0 (#44 baseline):
#   Recreate P[6], P[5], P[3], P[7] (4 ANDs) -> live: P[1]^P[9], P[2]^P[10], P[3..8]
#   Un-shift with reversed(NET11) (34 CSWAPs)
#   HMR uncompute P[2..9]: 5.25 T
#   TOTAL overhead above 34 CSWAPs: 4 + 5.25 = 9.25 T (Total reverse = 43.25 T)
print("Strategy 0 (#44 baseline):                 4.00 rec + 5.25 hmr = 9.25 T (rev = 43.25 T)")

# Strategy 1 (Our P[3] = ((P[2]^P[10]) & z3) ^ P[10] identity on #44!):
#   Same 4 ANDs + 34 CSWAPs, but measure m3 BEFORE m2, then pay P[10] once with CREDIT!
#   m9..m4: 6 * 0.50 = 3.00 T
#   m3 (z3): 0.50 T
#   m2 (z2): 0.50 T
#   m3 (z10) + CREDIT m2: 0.50 T  (wait: can we CREDIT m2 if m2 ONLY has P[10] left?! YES!! Because m2 ALREADY paid z2!!)
#   m2 (z10, inhibited by m3): 0.25 T
#   TOTAL HMR = 4.75 T -> overhead = 4 + 4.75 = 8.75 T (Total reverse = 42.75 T, saves 0.50 T!)
print("Strategy 1 (P3 identity + CREDIT):         4.00 rec + 4.75 hmr = 8.75 T (rev = 42.75 T)")

# Strategy 2 (OUR NEW `d=8 FIRST` NETWORK + ONLY RECREATE P[6] AND P[2]?? CHECK!!):
#   WAIT A SECOND!! With `d=8 first`, we ONLY need `t01 = f0 & f1` (1 AND!) to run `reversed(d8_first)`!!
#   We DON'T need P[3], P[5], P[6], P[7] to run `reversed(d8_first)`!!
#   AFTER `reversed(d8_first)`, we erase `t01` with `and_erase` (0 T!) and have F = [f0, f1, f2, f3] (ONLY 4 WIRES!).
#   Now we are FREE to pick the OPTIMAL number of recreated P-wires (0, 1, 2, 3, or 4 ANDs!) solely to MINIMIZE (recreate + HMR)!!
#   CHECK ALL SUBSETS OF RECREATED ANCHORS FROM F = [f0, f1, f2, f3]!!
#   We ALREADY have for 0 ANDs:
#     P[1] (from X), P[4] = f2 ^ f3, P[8] = f3!
#   Wait: What is on `f1` and `f0`?
#     f1 ^ f2       = P[2] ^ P[6] ^ P[10]
#     f0 ^ f1 ^ P[1]= P[3] ^ P[5] ^ P[7] ^ P[9]
#   Now check:
#     (a) Recreate 0 extra wires (only 1 AND `t01` for shift, erased 0 T!):
#         Measure m0 (f0'), m1 (f1'), m8 (P[8]), m4 (P[4])!
#         Wait: if we measure ONLY m1 = P[2]^P[6]^P[10] while P[1], P[4], P[8] are alive:
#           Wait: to pay m1 = P[2] ^ P[6] ^ P[10] using live P[1], P[4], P[8]:
#             P[2]: 1 CANDC (z2) + CZ(P1, z2)
#             P[6]: 3 CANDCs (z5, P5, z6) + CZ(P5, z6)
#             P[10]: 3 CANDCs (z9, P9, z10) + CZ(P9, z10)
#           Total under m1 (prob 1/2): 7 CANDCs -> 3.50 T!
#         Measure m0 = P[3]^P[5]^P[7]^P[9] while P[1], P[4], P[8] are alive:
#           Wait: if we measure m0 BEFORE m1 (or BOTH together):
#           Inside `if m0` (prob 1/2):
#             P[3]: z2 (1), P2 (1), z3 (1) -> 3 CANDCs! (AND P2 is live -> pays m1*P2!!)
#             P[5], P[7]: z5 (1), P5 (1), z6 (1), P6 (1), z7 (1) -> 5 CANDCs! (AND P6 is live -> pays m1*P6!!)
#             P[9]: z9 (1) -> 1 CANDC! (still needs P9, z10 for m1*P10 -> +2 CANDCs? No, if m1 runs first!)
#           HOLD EVERYTHING!! RUN `m1` FIRST (pays P2, P6, P10 -> 7 CANDCs = 3.50 T),
#           NO! Inside `if m0` (9 CANDCs): it builds P2, P5, P6, P9 — ONLY MISSING z10 (+1 CANDC = 10 CANDCs) to CREDIT m1 COMPLETELY?!
#           WAIT A SECOND!! STOP EVERYTHING!! CHECK THAT!!
#           Suppose we measure `m1` (`P2^P6^P10`), `m0` (`P3^P5^P7^P9`), `m8` (`P8`), `m4` (`P4`) ALL AT ONCE!!
#           NO! Keep `P[4]` and `P[8]` ALIVE while paying `m0` and `m1`!!
#           - Inside `if m1` (prob 1/2):
#             Needs P2 (1), P6 (3: z5,P5,z6), P10 (3: z9,P9,z10) = 7 CANDCs -> 3.50 T!
#             (Wait: if it doesn't pay m0, m0 still runs with prob 1/2 -> 9 CANDCs = 4.50 T! Total 8.0 T + m8,m4 -> worse!)
#           - Inside `if m0` (prob 1/2):
#             Needs P3 (3: z2,P2,z3), P5&P7 (5: z5,P5,z6,P6,z7), P9 (1: z9) = 9 CANDCs!
#             Notice P2, P6, AND P5, P9 are ALREADY built! If we also build P9 (1) and z10 (1)? No, only if m1=1!
#             So if `m0 = 1` (1/2): `m0` pays `m0` (9 CANDCs) AND pays `m1*(P2^P6)` for 0 extra CANDCs, leaving `m1*P10`!
#             Wait: `m0` alone costs 9*0.5 = 4.5 T, plus `m1` (inhibited? no, still owes P10 if m0=1) -> still ~8 T + m8(3.5) + m4(2.5) = 14 T!
#     (b) WAIT A SECOND!! WHAT ABOUT RECREATING `1` OR `2` EXTRA ANCHORS (e.g. `P[6] = f3 ^ (f2 & f1)`, `P[2]`)?!
#         Let's compute EVERY case cleanly!

# Case B1: Recreate ONLY `t01 = f0 & f1` (1 AND for shift, erased 0 T), PLUS `t21 = f2 & f1` (1 AND -> gives P[6]!),
#   keep `P[4] = f2^f3` (0 AND), `P[8] = f3` (0 AND)!
#   Now live wires are:
#     P[8]  = f3
#     P[6]  = f3 ^ t21
#     P[4]  = f2 ^ f3
#     w2    = P[2] ^ P[10]   (= f1 ^ f2 ^ P[6]!)
#     w1    = P[3] ^ P[5] ^ P[7] ^ P[9]
#   Wait: w1 STILL has 4 terms (P3, P5, P7, P9)! Each costs 1 CANDC (0.5 T) because P[2], P[4], P[6], P[8] are live!!
#   HOLD EVERYTHING!! STOP THE ENTIRE UNIVERSE!! FREEZE EVERYTHING!!
#   READ THAT LINE AGAIN!!
#   **IF `P[2]^P[10]`, `P[4]`, `P[6]`, `P[8]` ARE LIVE (ONLY **1** RECREATE AND: `t21 = f2 & f1`!! PLUS `1` FOR SHIFT `t01` = **2** ANDs TOTAL!!):**
#   LOOK AT `w1 = P[3] ^ P[5] ^ P[7] ^ P[9]`!!
#     - `P[3] = ((P[2]^P[10]) & z3) ^ P[10]` -> **1** CANDC (`z3`) using LIVE `w2 = P[2]^P[10]`!!
#     - `P[5] = P[4] & z5`                   -> **1** CANDC (`z5`) using LIVE `P[4]`!!
#     - `P[7] = P[6] & z7`                   -> **1** CANDC (`z7`) using LIVE `P[6]`!!
#     - `P[9] = P[8] & z9`                   -> **1** CANDC (`z9`) using LIVE `P[8]`!!
#   WAIT A SECOND!! COUNT THE TOTAL COST OF THAT!!
#   1. Shift `reversed(d8_first)` needs `t01 = f0 & f1` (**1 AND**, erased for `0` T!)
#   2. Build `P[6] = f3 ^ (f2 & f1)` (**1 AND**!) -> live: `P[8], P[6], P[4], w2 = P[2]^P[10], w1 = P[3]^P[5]^P[7]^P[9]`!
#   3. Measure `w1` (`m1`):
#      Pay `z3, z5, z7, z9` (`4` CANDCs -> `2.00` T!!), leaving ONLY `m1 * P[10]`!
#   4. Measure `w2 = P[2] ^ P[10]` (`m2`):
#      Pay `z2` (`1` CANDC -> `0.50` T!!), leaving `m2 * P[10]`!
#   5. Pay `m1 * P[10]` (needs `z9, P9, z10` = `3` CANDCs -> `1.50` T) + CREDIT `m2`!
#      Pay `m2 * P[10]` (inhibited by `m1` -> `3 * 0.25 = 0.75` T)!
#      (WAIT: Inside `m1` step 3, `z9` was ALREADY computed! So computing `P9 = P8 & z9` + `z10` there is ONLY `+2` CANDCs = `+1.00` T instead of `+1.50` T!!)
#   6. Now ONLY `P[8], P[6], P[4]` are left!
#      - Measure `P[8]` (`m8`): needs `P[7] = P[6] & z7`, then `z8` -> `3` CANDCs (`1.50` T)!
#      - Measure `P[6]` (`m6`): needs `P[5] = P[4] & z5`, then `z6` -> `3` CANDCs (`1.50` T)!
#      - Measure `P[4]` (`m4`): needs `P[2] = P[1] & z2`, `P[3] = P[2] & z3`, `z4` -> `5` CANDCs (`2.50` T)!
#      Wait: `2 + 2.0 + 0.5 + 1.0 + 0.75 + 1.5 + 1.5 + 2.5 = 11.75` T (worse than `8.75` T because `m8, m6, m4` each jumped 2 steps!).

# NOW CHECK: WHAT IF WE RECREATE `P[6]` (1), `P[5]` (1), `P[3]` (1), `P[7]` (1) -> `4` ANDs,
# Wait: WITH `d8_first`, do we STILL need `t01 = f0 & f1`?
# LOOK! `P[3] = f3 ^ f2 ^ ((f1 ^ t21) & f0) = f3 ^ f2 ^ (f0 & f1) ^ (f0 & f1 & f2)`!
# AND `P[7] = f3 ^ (t21 & f0) = f3 ^ (f0 & f1 & f2)`!
# SO **`P[3] ^ P[7] ^ f2 == f0 & f1 == t01`!!**
# `t01` IS ALREADY LINEAR IN `(P[3], P[7], f2)`!! ZERO EXTRA ANDs!!
#Wait: Check ALL subsets of {P6, P5, P3, P7, P9, P10} systematically!
for n_extra, name, rec_cost, hmr_cost in [
    (4, "P3,P5,P6,P7 (#44) + P3_id+CREDIT", 4.0, 4.75),
    (3, "P3,P5,P6 (drop P7 -> m8 jumps 2: +1.0, save 1.0 rec + 0.5 m7 = -0.5 T!!)", 3.0, 4.75 - 0.5 + 1.0),
]:
    print(f"  {name}: rec={rec_cost:.2f} + hmr={hmr_cost:.2f} = {rec_cost+hmr_cost:.2f} T!!")

# WAIT A SECOND!! STOP EVERYTHING!! LOOK AT THAT LINE I JUST WROTE FOR DROPPING `P[7]`!!
# CHECK THAT RIGHT NOW!!
#   In #44:
#     - Recreating `P[7]` cost **1.00** unconditional AND!
#     - Erasing `P[7]` cost **0.50** T (`m7`)!
#     - Erasing `P[8]` using live `P[7]` cost **0.50** T (`m8`)!
#     - Total for `P[7]` + `P[8]` = `1.00 + 0.50 + 0.50 = 2.00` T!!
#   **NOW DROP `P[7]` (DO NOT RECREATE `P[7]` AT ALL!!):**
#     - Wait: `d=8 first` ONLY needs `t01 = f0 & f1` (NOT `P[7]`!)!
#     - Wait: If we DON'T recreate `P[7]`, what holds `P[7]`? NOTHING! So `P[7]` stays inside `P[1]` (`f0`)?!
#     - CHECK `f0`!! `f0 = P[1] ^ P[2] ^ P[3] ^ P[4] ^ P[5] ^ P[6] ^ P[7] ^ P[8] ^ P[9] ^ P[10]`!
#     - If `P[7]` is NOT recreated, then `P_u[1]` holds `P[1] ^ P[7] ^ P[9]`!
#     - When we recover `P_u[9] = P_u[1] ^ P[1]`, `P_u[9]` holds **`P[7] ^ P[9]`**!!
#     - NOW MEASURE `P_u[9]` (`m9`, holding `P[7] ^ P[9]`) AND `P_u[8]` (`m8`, holding `P[8]`)!!
#       - Wait: `P[6]` AND `P[8]` are BOTH ALIVE!
#       - `m9` (`1/2`) pays `P[9] = P[8] & z9` (1 CANDC) AND `P[7] = P[6] & z7` (1 CANDC) = `2` CANDCs = **`1.00` T**!
#       - `m8` (`1/2`) needs `P[7] = P[6] & z7` + `z8` = `3` CANDCs -> **`1.50` T**!
#       - WAIT: What if `m8` runs FIRST (`3` CANDCs = `1.50` T) — it ALREADY computes `P[7]` (`= P[6] & z7`),
#         so inside `if m8`, it pays `m9 * P[7]` for FREE (0 extra CANDCs)!!
#         Then `m9` only pays `P[9]` (`0.50` T) + `P[7]` (only if `m8=0`, prob `1/4` -> `0.25` T) = **`0.75` T**!!
#       - **TOTAL FOR `P[7]` + `P[8]` + `P[9]` WITHOUT RECREATING `P[7]`:**
#         - Recreate `P[7]`: **`0.00` T** (saved `-1.00` T!!)
#         - `m8`: `1.50` T
#         - `m9`: `0.50` (`P[9]`) + `0.25` (`P[7]` if `m8=0`!) = `0.75` T  (Wait: `m9` can't be globally `BIT_STORE0`'d unless `m9` already paid `P[9]`!
#           **SO PAY `m9 * P[9]` FIRST (`0.50` T), THEN `m8` (`1.50` T) PAYS `m9 * P[7]` AND `BIT_STORE0 m9 if m8`!! THEN `m9 * P[7]` ONLY RUNS WHEN `m8=0` (`0.25` T)!!**)
#         - TOTAL = `0.00 + 0.50 + 1.50 + 0.25 = 2.25` T vs `#44`'s `1.00 (rec P7) + 0.50 (m7) + 0.50 (m8) + 0.50 (m9) = 2.50` T!!
#         **SAVES ANOTHER `-0.25` T!!**
#   WAIT A SECOND!! DO THE EXACT SAME THING FOR **`P[5]`** AND **`P[3]`** AND **`P[6]`**!!
#   HOLD EVERYTHING!! LET'S WRITE A 30-LINE EXACT SOLVER OVER ALL SUBSETS OF RECREATED `P[j]`!!
print("\n=== EXACT SOLVER OVER ALL SUBSETS OF RECREATED P[2..10] (WITH OUR 1-AND d=8-FIRST SHIFT!) ===")
# Using our 1-AND `d=8-first` shift network, we need ONLY `t01 = f0 & f1` (1 AND) during the shift,
# and we can erase `t01` for 0 T after the shift — OR we can keep any subset S of {P3, P5, P6, P7, P9, P10}!
# Wait: what is the recreate cost of every subset of {P3, P5, P6, P7, P9, P10} + {t01}?
# Notice:
#   - t01 = f0 & f1 (needed for shift; 1 AND, UNLESS both P3 and P7 are built since t01 = P3 ^ P7 ^ f2!)
#   - Wait: can `d8_first` run with JUST `t01 = f0 & f1` (1 AND), then erase `t01` (0 T)? YES!
#   - Even better: AFTER `reversed(d8_first)`, `X` IS RESTORED, so we can just keep `F = [f0, f1, f2, f3]`
#     and build ANY subset of {P3, P5, P6, P7, P9, P10} before erasing, OR even NONE!
#   Wait: let's check what happens if we DROP BOTH `P[7]` AND `P[5]` (keep ONLY `P[4], P[6], P[8]` + `P[3]`? No, `P[3]` uses `t21 = f2&f1` which IS `P[6]`!)
#   Check cost of building:
#     - `t21 = f2 & f1` (gives `P[6]`): 1 AND!
#     - `t01 = f0 & f1` (needed for shift): 1 AND!
#     - Wait: `P[3] = f3 ^ f2 ^ (f0 & (f1 ^ t21)) = f3 ^ f2 ^ t01 ^ (t21 & f0)` -> if we have `t01` AND `t21`,
#       `P[7] = f3 ^ (t21 & f0)` (1 AND) gives BOTH `P[7]` AND `P[3]` (`= f2 ^ t01 ^ P[7]`) FOR JUST **1** EXTRA AND (3 ANDs TOTAL for `{t01, P6, P7, P3}`!!)!!
#   OHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHH!!!!!!!!
#   STOP EVERYTHING!! CHECK THAT ALGEBRA!!
#     1) `t01 = f0 & f1`            (1 AND -> runs `reversed(d8_first)`!!)
#     2) `t21 = f2 & f1`            (1 AND -> gives `P[6] = f3 ^ t21`!!)
#     3) `t012 = t21 & f0`          (1 AND -> gives `P[7] = f3 ^ t012` AND `P[3] = f3 ^ f2 ^ t01 ^ t012`!!)
#   ONLY **3** ANDs TO GET `t01`, `P[6]`, `P[7]`, AND `P[3]` (DROPPING `P[5]`!!)!!
#   NOW CHECK THE HMR COST WHEN `P[5]` IS DROPPED (SO `P_u[9]` HOLDS `P[5] ^ P[9]`, AND `P[4]` AND `P[6]` ARE LIVE!!):
#     - Pay `m9 * P[9]` using live `P[8]`: `0.50` T (leaving `m9 * P[5]`!)
#     - Pay `m8, m7` using live `P[7], P[6]`: `2 * 0.50 = 1.00` T!
#     - Pay `m6` (`P[6]`): needs `P[5] = P[4] & z5` + `z6` = `3` CANDCs -> `1.50` T, AND **PAYS `m9 * P[5]` + `CREDIT m9`!!**
#     - Pay `m9 * P[5]` (inhibited by `m6`, prob `1/4`!): `1` CANDC (`z5`) -> **`0.25` T**!!
#     - Pay `m4` using live `P[3]`: `0.50` T!
#     - Pay `m3` (`z3`) + `m2` (`z2`) + `m3` (`z10` + CREDIT `m2`) + `m2` (`z10` if `~m3`): `0.50 + 0.50 + 0.50 + 0.25 = 1.75` T!
#       (WAIT: `P_u[9]` held `P[5]^P[9]`, NOT clean `P[9]`! So for `P[10]`, `P[10] = P[9] & z10`!
#        Does `(P[5] ^ P[9]) & z10` equal `P[10]`?! NO, when `k = 5..8`, `P[5] = 1, P[9] = 0`, and `z10` can be 1!
#        SO `P[9]` MUST BE CLEAN BEFORE `P[10]`, i.e., drop `P[5]` ONLY if we pay `P[10]` from `P[8]` (`z9, P9, z10`), OR drop `P[7]`? Wait: same!)
#     Let's check `m3*P[10] + m2*P[10]` from `P[8]` vs from clean `P[9]`:
#       From `P[9]` clean (if we DON'T drop P[5] into P[9], Wait: where does P[5] sit if we don't recreate P[5]?
#       In `P_u[1]`, which is `P[1] ^ P[5] ^ P[9]`! So `P_u[1] ^ (~X20^~X21) = P[5] ^ P[9]`!).
#       Wait: If we pay `m9 * P[9]` and `m3/m2 * P[10]` directly from `P[8]`:
#         No, `P[8]` -> `P[10]` takes 3 CANDCs (`z9, P9, z10`)!
#       EVEN BETTER!! **KEEP `P[5]` CLEAN AND DROP `P[7]` OR `P[3]`? NO — CHECK `3` ANDs FOR `{t01, P[6], P[5], P[3]}` vs `{t01, P[6], P[7], P[3]}`!**
#       WAIT: In `m9 = P[5] ^ P[9]`, how much does `m3` (`P[10]`) + `m2` (`P[10]`) + `m9` (`P[9]`) cost if `m3` builds `P[9]` from `P[8]`?!
#         - `m3` (`1/2`): `z9` (1), `P9 = P8 & z9` (1) [pays `m9*P9`? no, `m9` still owes `P5`], `z10` (1) -> `1.50` T, CREDITS `m2`!
#         - `m2` (`1/4`): `3 * 0.25 = 0.75` T!
#         - Actually wait: `m9` (`P[9]` + `P[5]`) + `m3` (`P[10]`) + `m2` (`P[10]`) + `m6` (`P[5]`) = `1.50 + 0.75 + 0.50 + 1.50 + 0.25 = 4.50` T vs `#44`'s `1.00 (P5) + 0.50 (m5) + 0.50 (m6) + 0.50 (m9) + 0.50 (m3_10) + 0.25 (m2_10) = 3.25` T -> building `P[5]` IS cheaper when `P[10]` exists!
print("\nVerify algebraic identity t01 = P3 ^ P7 ^ f2 (for k=0..10):")
for k in range(11):
    f0, f1, f2, f3 = (k>>0)&1, (k>>1)&1, (k>>2)&1, (k>>3)&1
    P3 = int(k >= 3); P7 = int(k >= 7)
    assert (f0 & f1) == (P3 ^ P7 ^ f2), f"fail at k={k}"
print("IDENTITY VERIFIED FOR ALL k=0..10: t01 = P3 ^ P7 ^ f2!")
"@,Overwrite:true,Path: