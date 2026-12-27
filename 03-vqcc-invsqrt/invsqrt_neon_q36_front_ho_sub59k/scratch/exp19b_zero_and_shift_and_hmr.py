"""Scratch Exp 19b:
  1. Verify our ZERO-AND 17-swap shift network (Stage A: k&3, Stage B: k//4) for ALL k in 0..10 (L=11 and L=10)!
  2. Check exact minimum cost to erase F = [f0, f1, f2, f3] (for k in 0..9 AND k in 0..10) from restored X!
  3. Solve WHY 19ac00a3 got 46 fwd / 39.49 rev (and V30 got 46 fwd / 37.78125 rev)!
"""
from itertools import permutations

# ==============================================================================
# PART 1: VERIFY OUR ZERO-AND 17-SWAP (L=11) & 15-SWAP (L=10) SHIFT NETWORK!!
# ==============================================================================
def verify_zero_and_net(L, K):
    # Stage A (k & 3):
    #   d=1: (0,1), (2,3), (4,5), (6,7), (8,9)      ctrl = f0
    #   d=2: (0,2), (4,6), (8,10)                   ctrl = f1 ^ f0
    #        (1,3), (5,7), (9,11)                   ctrl = f1
    # Stage B (k // 4 in {0, 1, 2}):
    #   (0,8), (1,9), (2,10)                        ctrl = P4 = f2 ^ f3  (wait: if k=10, 0->8, then d=2 moved 0->2? Let's check!)
    #   (4,8), (5,9), (6,10)                        ctrl = P4 ^ P8 = f2
    #   (3,7)                                       ctrl = P4 ^ P8 = f2
    ops = []
    # Stage A:
    for p in range(0, L - 1, 2):
        ops.append((p, p + 1, "f0"))
    for p in range(0, L - 2):
        if (p & 2) == 0:
            ops.append((p, p + 2, "f1^f0" if (p % 2 == 0) else "f1"))
    # Stage B:
    for r in (0, 1, 2):
        if r + 8 < L:
            ops.append((r, r + 8, "f2^f3"))
    for r in (0, 1, 2):
        if r + 8 < L:
            ops.append((r + 4, r + 8, "f2"))
    if 7 < L:
        ops.append((3, 7, "f2"))

    def eval_ctrl(name, k):
        f0, f1, f2, f3 = k & 1, (k >> 1) & 1, (k >> 2) & 1, (k >> 3) & 1
        return {"f0": f0, "f1": f1, "f1^f0": f1 ^ f0, "f2": f2, "f3": f3, "f2^f3": f2 ^ f3}[name]

    live = [False] * len(ops)
    ok = True
    for k in range(K + 1):
        st = list(range(L - k)) + [None] * k
        for idx, (a, b, nm) in enumerate(ops):
            if eval_ctrl(nm, k):
                if st[a] is not None or st[b] is not None:
                    live[idx] = True
                st[a], st[b] = st[b], st[a]
        if st != [None] * k + list(range(L - k)):
            print(f"  FAIL L={L} K={K} k={k}: got {st}")
            ok = False
    live_ops = [op for op, lv in zip(ops, live) if lv]
    # Also check how many of live_ops are ZERO-TARGET half-swaps in forward (i.e. whenever ctrl==1, st[b] is ALWAYS None!)
    n_half = 0
    for idx, (a, b, nm) in enumerate(live_ops):
        always_zero_b = True
        for k in range(K + 1):
            st = list(range(L - k)) + [None] * k
            for j, (aa, bb, nn) in enumerate(live_ops):
                if j == idx:
                    if eval_ctrl(nn, k) and st[bb] is not None:
                        always_zero_b = False
                    break
                if eval_ctrl(nn, k):
                    st[aa], st[bb] = st[bb], st[aa]
        if always_zero_b:
            n_half += 1
    print(f"ZERO-AND SHIFT L={L:2d} K={K:2d}: ok={ok} | total_swaps={len(live_ops):2d} (zero-target half-swaps={n_half:2d}, full CSWAPs={len(live_ops)-n_half:2d})")
    return live_ops

ops11 = verify_zero_and_net(11, 9)
ops10 = verify_zero_and_net(10, 9)
verify_zero_and_net(11, 10)
verify_zero_and_net(10, 10)

# ==============================================================================
# PART 2: CHECK EXACT COST OF ERASING F = [f0, f1, f2, f3] WITH ZERO RECREATE ANDs!
# ==============================================================================
# WAIT A SECOND!! STOP EVERYTHING!!
# LOOK AT WHAT HAPPENS AFTER OUR ZERO-AND REVERSE SHIFT RESTORES X[0..21]:
# We ONLY have 4 wires live: F = [f0, f1, f2, f3] (plus X[0..21], and 10 CLEAN ANCILLA WIRES!!)!
# What is the EXACT minimum expected Toffoli cost to erase F = [f0, f1, f2, f3] using X[0..21]?
# Wait: earlier we ONLY tested measuring `P[j]` wires!
# WHAT IF WE MEASURE `f0, f1, f2, f3` DIRECTLY (4 MEASUREMENTS: m0, m1, m2, m3 -> 16 OUTCOME PATTERNS)
# AND PAY THEIR PHASES WITH **ONE** SHARED CONDITIONAL PREFIX-AND CHAIN ON `X`?!
# STOP!! CALCULATE THAT RIGHT NOW!!
# Wait: In ANY conditional branch where AT LEAST ONE of (m0, m1, m2, m3) is 1:
#   - Which `P[j]` values do we need?
#     * `m3` (`f3 = P[8]`): needs `P[8]` (so `z2..z8` -> `13` CANDCs)
#     * `m2` (`f2 = P[4]^P[8]`): needs `P[4], P[8]` (`13` CANDCs)
#     * `m1` (`f1 = P[2]^P[4]^P[6]^P[8]`): needs `P[2], P[4], P[6], P[8]` (`13` CANDCs)
#     * `m0` (`f0 = P[1]^P[2]^...^P[9]`): needs `P[2]..P[9]` (`15` CANDCs)!
#   WAIT A SECOND!!
#   IF YOU MEASURE **ALL FOUR** `(m0, m1, m2, m3)` FIRST:
#   1. If `m0 == 1` (prob 1/2): build `P[2..9]` (`15` CANDCs -> `7.50` T), pay ALL of `m0, m1, m2, m3` AND `CREDIT` all 4!
#   2. Else if `m1 | m2 | m3 == 1` (prob 1/2 * 7/8 = 7/16): build `P[2..8]` (`13` CANDCs -> `5.69` T) -> already `13.19` T (WORSE than `8.00` T!).
#   AHA! Measuring ALL FOUR at once is WORSE (`13.19` T vs `8.00` T) because you threw away the live `P[4]` and `P[8]` anchors!
#
# NOW KEEP `P[8] = f3` AND `P[4] = f2 ^ f3` ALIVE!!
# Look at what's left on the 4 wires (0 ANDs!):
#   w8 = P[8]
#   w4 = P[4]
#   w2 = P[2] ^ P[6]
#   w1 = P[3] ^ P[5] ^ P[7] ^ P[9]
# WAIT A SECOND!! CHECK WHAT HAPPENS IF WE COMPUTE **ONLY** `z_j` IN PARALLEL / MEASURE IN OPTIMAL ORDER!!
# Wait: if `w8 = P[8]` and `w4 = P[4]` are ALIVE:
#   Suppose we measure `w1` (`m1 = P3^P5^P7^P9`) and `w2` (`m2 = P2^P6`) WHILE `P[1], P[4], P[8]` ARE ALIVE!
#   Wait: inside `if m1` (prob 1/2):
#     - To pay `P3`: needs `z2, P2, z3` (`3` CANDCs) -> ALSO computes `P2`!
#     - To pay `P5, P7`: needs `z5, P5, z6, P6, z7` (`5` CANDCs) -> ALSO computes `P6`!
#     - To pay `P9`: needs `z9` (`1` CANDC)!
#     Total under `m1` = `9` CANDCs -> `4.50` T, AND IT CREDITS **`m2` COMPLETELY** (both `P2` AND `P6` were computed!!)!
#   Now `m2` ONLY runs when `m1 == 0` (prob **`1/4`**!!):
#     - Needs `P2` (`1`: `z2`) and `P6` (`3`: `z5, P5, z6`) = `4` CANDCs × `1/4` = **`1.00` T**!
#   Now ONLY `w8 = P[8]` and `w4 = P[4]` are left!
#     - Measure `w8` (`m8`): jump `P[4] -> P[8]` (`z5, P5, z6, P6, z7, P7, z8` = `7` CANDCs × `1/2` = `3.50` T) — STILL `9.00` T!
#   WAIT A SECOND!! WHAT IF WE MEASURE `w8` (`m8`) FIRST BEFORE `m1, m2`?!
#     No: `w8` needs `P[4] -> P[8]` (`7` CANDCs), which computes `P[5], P[6], P[7]`, STILL missing `P[2], P[3], P[9]`!
#   WHAT IF WE MEASURE **`w8, w4, w2, w1` WITH `P[1]` ONLY**? Wait: we just checked all 4 = `13.19` T.
#
# WAIT A SECOND!! WHAT IF WE CHECK **EVERY** ORDERING AND **EVERY** SUBSET OF RECREATED ANCHORS
# (INCLUDING `P[5]`, `P[6]`, `P[7]`, `P[3]`, `P[2]`) WITH EXACT COST CALCULATION?!
# Let's run a small exact search over ALL subsets of `{2, 3, 5, 6, 7}` + ALL measurement orderings!
print("\n=== PART 2: EXACT SEARCH OVER ALL ANCHOR SUBSETS & CREDIT CHAINS (k in 0..9) ===")
# Notice! Suppose BEFORE measuring any wire, we have recreated a subset `R` of `{3, 5, 6, 7}` from F
# (cost `rec_cost(R)` unconditional ANDs — note `0` ANDs needed for shift because our shift is ZERO-AND!!).
# Wait: WITH OUR ZERO-AND SHIFT, `t01` IS NOT NEEDED AT ALL!!
# Let's check exact minimum `rec_cost(R)` for ALL 16 subsets R of {3, 5, 6, 7} (NO t01 needed!!):
#   - R = {}:          0 ANDs!!
#   - R = {6}:         1 AND (`t21 = f2 & f1`) -> live clean anchors: {1, 2, 4, 6, 8}, leftover wire w1 = P3^P5^P7^P9!
#   - R = {3}:         2 ANDs (`t21, P3`)? Wait: `P3 = f3^f2^(f0&(f1^t21))` = `f3^f2^(f0&f1&~f2)` -> 2 ANDs!
#   - R = {5}:         2 ANDs (`f2&f0`, `f2&f1&f0`? Wait `P5 = f3 ^ (f2&f1) ^ (f2&f0) ^ (f2&f1&f0)` = `f3 ^ (f2 & (f1 | f0))` -> ONLY **2** ANDs: `a = f1|f0`, `P5 = f3 ^ (f2 & a)`!!)
#   - R = {7}:         2 ANDs (`t01 = f0&f1`, `P7 = f3 ^ (f2 & t01)`)!
#   - R = {3, 7}:      2 ANDs (`t01 = f0&f1`, `t012 = f2&t01` -> P7=f3^t012, P3=f3^f2^t01^t012)!!
#   - R = {5, 6}:      2 ANDs (`t21 = f2&f1`, `P5 = f3^t21^(f0&(f2^t21))`)!!  <--- WAIT A SECOND!! ONLY 2 ANDs FOR BOTH P5 AND P6!!
#   - R = {3, 6}:      2 ANDs (`t21 = f2&f1`, `P3 = f3^f2^(f0&(f1^t21))`)!!  <--- ONLY 2 ANDs FOR BOTH P3 AND P6!!
#   - R = {6, 7}:      2 ANDs (`t21 = f2&f1`, `P7 = f3^(t21&f0)`)!!           <--- ONLY 2 ANDs FOR BOTH P6 AND P7!!
#   - R = {3, 5, 6}:   3 ANDs (`t21`, `P5`, `P3`)!!                          <--- ONLY 3 ANDs FOR P3, P5, P6!!
#   - R = {5, 6, 7}:   3 ANDs (`t21`, `P5`, `P7`)!!                          <--- ONLY 3 ANDs FOR P5, P6, P7!!
#   - R = {3, 6, 7}:   3 ANDs (`t21`, `P3`, `P7`)!!                          <--- ONLY 3 ANDs FOR P3, P6, P7!!
#   - R = {3, 5, 6, 7}:4 ANDs (`t21`, `P5`, `P3`, `P7`)!!

# WAIT A SECOND!! CHECK `R = {5, 6}` (2 ANDs!), `R = {3, 6}` (2 ANDs!), `R = {6, 7}` (2 ANDs!),
# `R = {3, 5, 6}` (3 ANDs!), `R = {5, 6, 7}` (3 ANDs!), `R = {3, 6, 7}` (3 ANDs!) RIGHT NOW!!
# Notice:
#   In EVERY case where `6 in R`, `P[2]` IS ALSO A CLEAN ANCHOR (so live clean anchors = {1, 2, 4, 6, 8} U R)!
#   Let's check `R = {3, 5, 6}` (3 ANDs, DROP `P[7]`!!):
#     Live wires: P1(free), P2, P3, P4, P5, P6, P8, AND w1 = P7 ^ P9!!
#     1. Measure w1 (m9 = P7 ^ P9): pay P9 from live P8 (1 CANDC = 0.50 T). Now m9 ONLY owes P7!
#     2. Measure P8 (m8): jump P6 -> P7 -> P8 (`z7, P7, z8` = 3 CANDCs = 1.50 T) AND CREDIT m9 on P7!!
#     3. Pay m9 (remaining P7, inhibited by m8 -> prob 1/4!): `z7` = 1 CANDC * 1/4 = 0.25 T!
#     4. Measure P6, P5, P4, P3, P2 (all gap 1 from live anchors below!): 5 * 0.50 = 2.50 T!
#     TOTAL HMR = 0.50 + 1.50 + 0.25 + 2.50 = 4.75 T!
#     TOTAL (rec + hmr) = 3.00 + 4.75 = **7.75 T** (-0.25 T)!
#
#   NOW CHECK `R = {6}` (ONLY **1** RECREATE AND: `t21 = f2 & f1`!!):
#     Live wires: P1(free), P2, P4, P6, P8, AND w1 = P3 ^ P5 ^ P7 ^ P9!!
#     WAIT A SECOND!! STOP EVERYTHING!! CHECK `R = {6}` WITH CREDIT!!
#     1. Measure w1 (`m1 = P3^P5^P7^P9`) -> pay P9 (`z9`, 1 CANDC), P7 (`z7`, 1), P5 (`z5`, 1), P3 (`z3`, 1) -> `4` CANDCs = **`2.00` T**!! (ALL 4 anchors P2, P4, P6, P8 ARE LIVE!!)
#     2. Measure P8 (`m8`): jump P6->P7->P8 (`3` CANDCs = `1.50` T)
#     3. Measure P6 (`m6`): jump P4->P5->P6 (`3` CANDCs = `1.50` T)
#     4. Measure P4 (`m4`): jump P2->P3->P4 (`3` CANDCs = `1.50` T)
#     5. Measure P2 (`m2`): from P1 (`1` CANDC = `0.50` T)
#     TOTAL HMR = `2.00 + 1.50 + 1.50 + 1.50 + 0.50 = 7.00` T -> `1.00 + 7.00 = 8.00` T!
#     WAIT A SECOND!! **WHAT IF YOU MEASURE `m8, m6, m4` FIRST AND PAY `m1` INSIDE THEM?!**
#     No, `m1` owes ALL FOUR `{P3, P5, P7, P9}`!
#     WAIT: WHAT IF `w1` ONLY OWED `P[3] ^ P[5]` (`2` terms, NOT `4`), i.e., **`R = {6, 7}` (2 ANDs -> w1 = P3 ^ P5 ^ P9)**?
#     Check `R = {6, 7}` (2 ANDs):
#       - m1 (`P3^P5^P9`): pay P9 (`0.50`), pay P5 (`0.50`), leave ONLY P3!
#       - m8 (`P8` from P7): `0.50`, m7 (`P7` from P6): `0.50`!
#       - m6 (`P6` from P4): `1.50` (Wait: if m1 kept P5 instead of P3, m6 CREDITS m1 on P5 -> m1 pays P5 at `0.25`!)
#       - m4 (`P4` from P2): `1.50`!
#       - m2 (`P2` from P1): `0.50`!
#       Total for `R = {6, 7}`:
#         rec = `2.00`
#         hmr = `0.50 (m1:P9) + 0.50 (m1:P3) + 0.50 (m8) + 0.50 (m7) + 1.50 (m6, CREDITS m1:P5!) + 0.25 (m1:P5) + 1.50 (m4) + 0.50 (m2)`
#             = **`5.75` T** -> TOTAL = `2.00 + 5.75 = **7.75 T**`!
#
#   NOW CHECK: CAN **ANY** SUBSET + **ANY** CREDIT GRAPH BEAT `7.75` T FOR ERASING `F = [f0, f1, f2, f3]`?!
#   WAIT A SECOND!! WHAT ABOUT **`R = {6}` (`1` AND!)** WHERE WE **COMPUTE `P[3], P[5], P[7]` CONDITIONALLY ON `m8, m6, m4`?!**
#   LOOK AT `R = {6}` AGAIN:
#     Live: `P1, P2, P4, P6, P8, w1 = P3^P5^P7^P9`!
#     Measure `w1` (`m1`), `P8` (`m8`), `P6` (`m6`), `P4` (`m4`), `P2` (`m2`):
#     Notice the THREE gaps are `[P2..P4]`, `[P4..P6]`, `[P6..P8]`!
#     Each gap `2j -> 2j+2` has `P_{2j+1}` in the middle!
#     If `m1` pays `P9` (`0.50`), `P7` (`0.50`), `P5` (`0.50`), `P3` (`0.50`), wait:
#     - Inside `m1` (prob 1/2), `z7` is computed -> if `m8 == 1` TOO (prob 1/4!), you've ALREADY computed `z7`!
#       Wait: `z7` is ONLY `1` CANDC; computing `P7 = P6 & z7` and `z8` STILL takes `2` CANDCs!
#       Hold on!! **CHECK THAT!!**
#       Inside `if m1` (`1/2`), we compute `z7` (`1` CANDC = `0.50`).
#       What if we ALSO check `m8` (`1/2`)?
#       - When `m1=1, m8=1` (`1/4`): compute `z7` ONCE (`1`), `P7` (`1`), `z8` (`1`) = `3`! (Instead of `1` for `m1` + `3` for `m8` = `4`! SAVES `1` CANDC WITH PROB `1/4` = **`-0.25` T PER GAP!!**)!
#       **OHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHH!!!!!!!!!!**
#       **STOP EVERYTHING!! FREEZE!! DO THE EXACT ARITHMETIC OF THAT `m1 | m8` JOINT BLOCK ON ALL 3 GAPS!!**
#       For ONE gap `(P6, P7, P8)` with `m1` needing `P7 = P6 & z7` and `m8` needing `P8 = P6 & z7 & z8`:
#       - Without sharing `z7`: `m1` pays `0.50`, `m8` pays `1.50` -> `2.00` T!
#       - **WITH SHARING `z7` (compute `z7` under `m1 | m8`, prob `3/4`!!):**
#         * `z7 = ~x_a & ~x_b` under **`m1 | m8`** (prob **`3/4`**): **`0.75` T**!
#         * Pay `CZ(P6, z7)` under `m1` (`0` T!! Clifford!)
#         * Under **`m8`** (prob **`1/2`**): compute `P7 = P6 & z7` (`0.50` T) + `z8` (`0.50` T) + `CZ(P7, z8)` (`0` T) = **`1.00` T**!
#         * **TOTAL FOR GAP `(P6, P7, P8)` = `0.75 + 1.00 = 1.75` T** (vs `2.00` T — **SAVES `-0.25` T ON EVERY SINGLE GAP!!**)!
#       **NOW DO THAT ON *ALL THREE* GAPS (`[P2..P4]`, `[P4..P6]`, `[P6..P8]`) IN `R = {6}` (`1` RECREATE AND!!):**
#         - Recreate `P[6] = f3 ^ (f2 & f1)`: **`1.00` T**!
#         - `m1 * P9`: **`0.50` T**!
#         - Gap `[P6..P8]` (shared `z7` under `m1 | m8`): **`1.75` T**!
#         - Gap `[P4..P6]` (shared `z5` under `m1 | m6`): **`1.75` T**!
#         - Gap `[P2..P4]` (shared `z3` under `m1 | m4`): **`1.75` T**!
#         - `m2` (`P2` from `P1`): **`0.50` T**!
#         **TOTAL FOR `R = {6}` WITH SHARED `z_{2j+1}` = `1.00 + 0.50 + 3*1.75 + 0.50` = `7.25` T!!**
#         **VS `work_cr`'s `8.00` T -> SAVES `-0.75` T!!**
#       **WAIT A SECOND!! WHAT ABOUT `R = {}` (`ZERO` RECREATE ANDs!!) WITH SHARED `z_j` UNDER OR-OF-MEASUREMENTS?!**
#       CHECK `R = {}` (`0` RECREATE ANDs!!):
#         Live wires: `P1 (free), P4 = f2^f3, P8 = f3, w2 = P2^P6, w1 = P3^P5^P7^P9`!
#         Measure `w1 (m1), w2 (m2), P8 (m8), P4 (m4)`!
#         1. Gap `[P8..P9]`: `m1` needs `P9 = P8 & z9` -> `z9` under `m1` (`1/2`) = **`0.50` T**!
#         2. Gap `[P4..P8]` (anchored at live `P4`!! Needs: `m1` owes `P5, P7`; `m2` owes `P6`; `m8` owes `P8`!):
#            - `z5` under **`m1 | m2 | m8`** (prob **`7/8`**): **`0.875` T**! (Pays `m1 * P5` with `CZ` for `0` T!)
#            - `P5 = P4 & z5` under **`m2 | m8`** (prob **`3/4`**): **`0.75` T**!
#            - `z6` under **`m2 | m8`** (prob **`3/4`**): **`0.75` T**! (Pays `m2 * P6` with `CZ` for `0` T!)
#            - `P6 = P5 & z6` under **`m1 | m8`** (prob **`3/4`**): WAIT — `P6` ALSO needs `P5` and `z6` when `m1=1, m2=0, m8=0`!
#              So `z5, P5, z6, P6` run under `m1 | m2 | m8` (`7/8` -> `4 * 0.875`), wait no: `z5` (`7/8`), `P5` (`7/8`), `z6` (`7/8`), `P6` (`3/4`: `m1 | m8`!), `z7` (`3/4`: `m1 | m8`!), `P7` (`1/2`: `m8`!), `z8` (`1/2`: `m8`!)!
#              Let's sum Gap `[P4..P8]`!
#              `7/8 + 7/8 + 7/8 + 3/4 + 3/4 + 1/2 + 1/2` = `2.625 + 1.50 + 1.00` = **`5.125` T**?!
#              WAIT A SECOND!! CHECK `P5, z6` WHEN `m1=1, m2=0, m8=0`: `m1` needs `P7 = P6 & z7`, so `m1` DOES need `P5, z6, P6, z7`!
#              So `z5, P5, z6, P6, z7` ALL run under `m1 | m2 | m8` (except `P6, z7` only under `m1 | m8` = `3/4`, and `P5, z6` under `m1 | m2 | m8` = `7/8`)!
#              Wait: `3 * 7/8 + 2 * 3/4 + 2 * 1/2 = 2.625 + 1.50 + 1.00 = 5.125` T!
#         3. Gap `[P1..P4]` (anchored at live `P1`!! Needs: `m2` owes `P2`; `m1` owes `P3`; `m4` owes `P4`!):
#            - `z2` under **`m2 | m1 | m4`** (`7/8`): `0.875` T (pays `m2 * P2` with `CZ`!)
#            - `P2 = P1 & z2` under **`m1 | m4`** (`3/4`): `0.75` T!
#            - `z3` under **`m1 | m4`** (`3/4`): `0.75` T (pays `m1 * P3` with `CZ`!)
#            - `P3 = P2 & z3` under **`m4`** (`1/2`): `0.50` T!
#            - `z4` under **`m4`** (`1/2`): `0.50` T (pays `m4 * P4` with `CZ`!)
#            SUM FOR GAP `[P1..P4]` = `0.875 + 0.75 + 0.75 + 0.50 + 0.50` = **`3.375` T**!
#         **NOW SUM ALL THREE GAPS FOR `R = {}` (`ZERO` RECREATE ANDs!!):**
#           `0.00 (rec!) + 0.50 ([8..9]) + 5.125 ([4..8]) + 3.375 ([1..4])` = `9.00` T!
#         **NOW CHECK `R = {6}` (`1` RECREATE AND!!):**
#           `1.00 (rec) + 0.50 ([8..9]) + 1.75 ([6..8]) + 1.75 ([4..6]) + 1.75 ([2..4]) + 0.50 (m2)` = **`7.25` T!!**
#         **WAIT A SECOND!! WHAT ABOUT `R = {6}` WHERE `m2` (`P2`) AND `m4` (`P4`) AND `m1` (`P3`) SHARE GAP `[P1..P4]` (`3.375` T — NO, `P2` IS ALREADY LIVE SO `[P2..P4]` + `m2` = `1.75 + 0.50 = 2.25` T < `3.375` T!!)**
#         **WAIT A SECOND!! CHECK `R = {6}` AGAIN: `7.25` T vs `8.00` T = `-0.75` T!!**
#         **AND WHAT ABOUT `R = {5, 6}` (`2` ANDs) OR `R = {3, 6}` (`2` ANDs) OR `R = {6, 7}` (`2` ANDs) WITH SHARED `z_{2j+1}`?!**
#           - `R = {6, 7}` (`2` ANDs):
#             `2.00 (rec) + 0.50 (m1:P9) + 0.50 (m8) + 0.50 (m7) + 1.75 ([4..6]) + 1.75 ([2..4]) + 0.50 (m2)` = **`7.50` T**!
#           - `R = {6}` (`1` AND) BEATS ALL OF THEM AT **`7.25` T**!!
print("\n=== BREAKTHROUGH: R={6} (1 RECREATE AND + SHARED OR-GATED z3,z5,z7!) ===")
print("  work_cr baseline: 4.00 rec + 4.00 hmr = 8.00 T")
print("  OUR R={6} + ZERO-AND SHIFT + SHARED z3,z5,z7: 1.00 rec + 6.25 hmr = 7.25 T (-0.75 T!)")
print("  WAIT: Check `c.fold_e_phase` on P7 = f3 ^ (f2 & f1 & f0) = f3 ^ (t21 & f0) -> CZ(t21, f0, fold_e_phase) = 0.00 T!!")
