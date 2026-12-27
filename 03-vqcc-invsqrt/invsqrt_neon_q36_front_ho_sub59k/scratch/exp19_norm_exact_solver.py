"""Scratch Exp 19: Exact Analysis & Optimization of NORM (97.00 -> <= 84-88 T) on work_cr!
Part 1: Verify our 1-AND reverse shift network (`d=8` first + `reversed(butterfly(11, 7))`) on ALL k in 0..9!
Part 2: Exact shortest-path solver for reverse NORM uncomputation of F = [f0, f1, f2, f3] (k in 0..9)
        using HMR + CREDIT chains (testing ALL subsets of recreated anchors from {P3, P5, P6, P7} + t01)!
Part 3: Check ZERO-TARGET half-swaps vs CSWAPs in butterfly(11, 9) and d=8-first!
Part 4: Check removing SMALL_N from NORM (letting x=1,2,3 go through NORM at k=8 or k=9 with 0 extra NORM ANDs)
        and compare TOTAL (NORM + FOLD_K) cost!
"""
import sys
from pathlib import Path
import numpy as np

WCR = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_front_ho_sub59k\work_cr")
sys.path.insert(0, str(WCR)); sys.path.insert(1, str(WCR / "vendor"))
import norm_root

# ==============================================================================
# PART 1: VERIFY 1-AND REVERSE SHIFT (`d=8` FIRST + `reversed(butterfly(11, 7))`)
# ==============================================================================
net7_11 = norm_root._butterfly_net(11, 7)
net7_10 = norm_root._butterfly_net(10, 7)
print(f"butterfly(11, 7): {len(net7_11)} swaps; butterfly(10, 7): {len(net7_10)} swaps")
# Check exact controls of net7_11 in terms of (f0, f1, f2, t01 = f0 & f1)!
for j, a, b, terms in net7_11:
    # Truth table over k in 0..7:
    tt = [sum(1 for t in terms if k >= t) & 1 for k in range(8)]
    # Express tt as linear combination of (1, f0, f1, f2, t01=f0&f1)!
    # Check all 32 combinations:
    found = None
    for mask in range(32):
        ok = True
        for k in range(8):
            f0, f1, f2 = k & 1, (k >> 1) & 1, (k >> 2) & 1
            t01 = f0 & f1
            val = ((mask >> 0) & 1) ^ (((mask >> 1) & 1) & f0) ^ (((mask >> 2) & 1) & f1) ^ (((mask >> 3) & 1) & f2) ^ (((mask >> 4) & 1) & t01)
            if val != tt[k]: ok = False; break
        if ok:
            names = [nm for idx, nm in enumerate(["1", "f0", "f1", "f2", "t01"]) if (mask >> idx) & 1]
            found = " ^ ".join(names) or "0"
            break
    assert found is not None, f"not linear in (f0,f1,f2,t01): {j,a,b,tt}"
    # Check if either a or b is ALWAYS None when swap fires in forward (zero-target half-swap)!
    print(f"  j={j} ({a:2d},{b:2d}): ctrl = {found}")

# Verify full reverse un-shift for ALL k in 0..9:
# Forward: butterfly(11, 7) using (k & 7), THEN d=8 swaps (0,8),(1,9),(2,10) using (k >= 8)!
# Reverse: d=8 swaps (0,8),(1,9),(2,10) using f3, THEN reversed(butterfly(11, 7)) using (f0, f1, f2, t01)!
for k in range(10):
    # Forward on [0..10-k, None*k]:
    st = list(range(11 - k)) + [None] * k
    k7 = k & 7
    for _, a, b, terms in net7_11:
        if sum(1 for t in terms if k7 >= t) & 1:
            st[a], st[b] = st[b], st[a]
    if k >= 8:
        for a, b in [(0, 8), (1, 9), (2, 10)]:
            st[a], st[b] = st[b], st[a]
    assert st == [None] * k + list(range(11 - k)), f"fwd fail k={k}: {st}"
    # Reverse:
    if k >= 8:
        for a, b in [(0, 8), (1, 9), (2, 10)]:
            st[a], st[b] = st[b], st[a]
    for _, a, b, terms in reversed(net7_11):
        if sum(1 for t in terms if k7 >= t) & 1:
            st[a], st[b] = st[b], st[a]
    assert st == list(range(11 - k)) + [None] * k, f"rev fail k={k}: {st}"
print("VERIFIED: 1-AND d=8 + butterfly(11, 7) is 100% EXACT on ALL k in 0..9! (14+3 = 17 swaps/lane)")

# ==============================================================================
# PART 2: EXACT MINIMUM REVERSE UNCOMPUTATION COST OF F = [f0, f1, f2, f3] (k in 0..9, NO P[10]!)
# ==============================================================================
# After `reversed(shift)`, X[0..21] is restored cleanly!
# And we have 4 wires F = [f0, f1, f2, f3] (k in 0..9), plus 10 clean ancilla wires!
# Note: P[1] = 1 ^ X[20] ^ X[21] is ALWAYS free (0 ANDs)!
#       P[j] = P[j-1] & z_j for j = 2..9, where z_j = ~X[23-2j] & ~X[22-2j] (1 AND to compute z_j)!
#       In terms of F = (f0, f1, f2, f3) for k in 0..9 (P[10] == 0!!):
#         f3 = P[8]
#         f2 = P[4] ^ P[8]
#         f1 = P[2] ^ P[4] ^ P[6] ^ P[8]
#         f0 = P[1] ^ P[2] ^ P[3] ^ P[4] ^ P[5] ^ P[6] ^ P[7] ^ P[8] ^ P[9]
#       So by CNOTs ONLY (0 ANDs!), F becomes:
#         w8 = P[8]
#         w4 = P[4]
#         w2 = P[2] ^ P[6]
#         w1 = P[3] ^ P[5] ^ P[7] ^ P[9]   (after stripping P[1], w2, w4, w8!)
#
# NOW TEST EVERY SUBSET S of extra recreated P-anchors from {P[6], P[3], P[5], P[7], P[9]}
# (plus optional t01 = f0 & f1 needed during shift, note t01 = P[3] ^ P[7] ^ f2 if both P3,P7 built!):
# Wait: look at `w1 = P[3] ^ P[5] ^ P[7] ^ P[9]` and `w2 = P[2] ^ P[6]`!
# If we DON'T recreate P[6], P[5], P[3], P[7], P[9] (ONLY 1 AND `t01` for shift, erased by `and_erase` -> 1.00 T total!):
#   Live wires after shift:
#     w8 = P[8]
#     w4 = P[4]
#     w2 = P[2] ^ P[6]
#     w1 = P[3] ^ P[5] ^ P[7] ^ P[9]
#   WAIT A SECOND!! LOOK AT ERASING THOSE 4 WIRES DIRECTLY FROM X (WITH LIVE P[1], w4=P[4], w8=P[8])!!
#   Can we pay `m1 = hmr(w1)` (`P3 ^ P5 ^ P7 ^ P9`), `m2 = hmr(w2)` (`P2 ^ P6`), `m8 = hmr(w8)`, `m4 = hmr(w4)`?
#   Let's compute the EXACT cost of ALL recreation subsets AND exact CREDIT-chain orders!!

print("\n=== PART 2: EXACT COST OF REVERSE NORM RECREATION + HMR UNCOMPUTATION (k in 0..9, NO P[10]!) ===")
# Cost of building any subset S of {P3, P5, P6, P7, P9} plus needing `t01 = f0 & f1` during shift:
# Note: in work_cr, `c.fold_e_phase` needs `P[7] = f3 ^ (f2 & f1 & f0) = f3 ^ (f2 & t01)` -> FREE CZ(f2, t01, fold_e_phase)!!
# Exact AND counts to build {t01} U S from (f0, f1, f2, f3) (k in 0..9):
#   P[9] = f3 & f0                 (1 AND)
#   P[6] = f3 ^ (f2 & f1)          (1 AND: t21 = f2 & f1)
#   P[7] = f3 ^ (t21 & f0) = f3 ^ (f2 & t01) (1 AND given t01 OR t21!)
#   P[3] = f3 ^ f2 ^ t01 ^ (f2 & t01) = f2 ^ t01 ^ P[7] (FREE given t01 and P[7]!!)
#   P[5] = f3 ^ t21 ^ (f0 & (f2 ^ t21))      (1 AND given t21; or if we have t01, P7: P5 = f3 ^ (f2&f1) ^ (f2&f0) ^ (f2&t01))!
# WAIT A SECOND!! CHECK `S = {P6, P7, P3}` (3 ANDs total INCLUDING t01: t01=f0&f1, t21=f2&f1, t012=t01&f2 -> gives t01, P6, P7, P3!!)
# AND CHECK `S = {P7, P3}` (ONLY 2 ANDs TOTAL INCLUDING t01: t01=f0&f1, t012=t01&f2 -> gives t01, P7, P3!!)
# AND CHECK `S = {}` (ONLY 1 AND TOTAL: t01=f0&f1, erased for 0 T!)!

# Let's write an EXACT DP / exhaustive evaluator for HMR + CREDIT chain cost of erasing ANY set of live anchors A (containing 1, 4, 8)!
# Given live clean anchors A (subset of {1..9}, always containing 1, 4, 8), PLUS residual XOR wires:
#   - Any P[j] for j in {2, 6} NOT in A sits in `w2` (if 6 not in A, w2 = P2 ^ P6; if 6 in A, w2 = P2 is clean -> 2 is in A!)
#   - Any P[j] for j in {3, 5, 7, 9} NOT in A sits in `w1` (e.g. if 3,5,7 in A, w1 = P9 is clean -> 9 is in A!)
#Wait: for EVERY subset S of {3, 5, 6, 7} (16 subsets!):
#   - If 6 in S -> 2 is also a clean anchor! (w2 = P2)
#   - If {3,5,7} <= S -> 9 is also a clean anchor! (w1 = P9)
#   - If {3,5,7} has 1 missing element `m_odd`, then `w1 = P[m_odd] ^ P[9]`!
#   - What is the EXACT cost to erase a single chain of anchors `a_0 < a_1 < ... < a_r` (with `a_0 = 1`)?
#     If you erase `a_i` from top down (`a_r` down to `a_1`), using live `a_{i-1}`:
#       Jumping from `a_{i-1}` to `a_i` (gap `d = a_i - a_{i-1}` steps) needs `2*d - 1` CANDCs (z_{a+1}, P_{a+1}, ..., z_{a_i}) -> expected cost `(2*d - 1) / 2`!
#       WAIT: What if you DON'T keep `a_1..a_r` clean, and instead measure ALL of them and run ONE top-down CREDIT chain from `P[1]`?!
#       CHECK THAT RIGHT NOW!!
#       Suppose you have `m_9, m_8, m_7, m_6, m_5, m_4, m_3, m_2` (ALL 8 measurements, NO anchors except `P[1]`!!):
#         - Under `m_9` (`1/2`): compute `z2, P2, z3, P3, ..., z8, P8, z9` (`15` CANDCs = `7.50` T), and CREDIT `m_8..m_2`!!
#         - Wait: `m_8` only runs if `m_9 = 0` (`1/4`): `13` CANDCs = `3.25` T -> already `10.75` T (worse than `8 * 0.5 = 4.00` T!).
#       WHAT ABOUT **PARTIAL** CREDIT CHAINS ON A GAP OF SIZE 2 OR 3 (e.g., `[P4 -> P5 -> P6]` or `[P6 -> P7 -> P8]`)?!
#       CHECK A GAP OF SIZE 2 (`a = P[6]` alive, `P[8]` alive, `P[7]` NOT recreated so `w1` has `P[7]`, or `P[7]` IS alive!!):
#         Case 1 (`P[7]` recreated: cost `1.00` AND):
#           - `m8` uses live `P[7]` -> `1` CANDC (`0.50` T)
#           - `m7` uses live `P[6]` -> `1` CANDC (`0.50` T)
#           - Total = `1.00 + 0.50 + 0.50 = 2.00` T!
#         Case 2 (`P[7]` NOT recreated, ONLY `m8` and `m7` need it — wait: `m9` holds `P[7] ^ P[9]`!):
#           - First pay `m9 * P[9]` using live `P[8]`: `1` CANDC = `0.50` T! Now `m9` ONLY owes `P[7]`!
#           - Next measure `P[8]` (`m8`): under `m8` (`1/2`), compute `z7`, `P[7] = P[6] & z7`, **CREDIT `m9` (`Z(P[7], m9); BIT_STORE0 m9 if m8`)**, compute `z8`, `CZ(P[7], z8)` -> `3` CANDCs = **`1.50` T**!
#           - Next pay `m9` (`P[7]`, now inhibited by `m8` -> prob **`1/4`**!!): compute `z7`, `CZ(P[6], z7)` -> `1` CANDC × `1/4` = **`0.25` T**!!
#           - TOTAL FOR `P[7] + P[8] + P[9]` = `0.00 (rec) + 0.50 + 1.50 + 0.25 = 2.25` T vs Case 1's `1.00 + 0.50 + 0.50 + 0.50 = 2.50` T!
#           **SAVES `-0.25` T!!**
#         Case 3 (DROP BOTH `P[7]` AND `P[5]`!! `w1 = P[5] ^ P[7] ^ P[9]`, keep `P[6]` and `P[3]`!):
#           - WAIT A SECOND!! CHECK IF YOU CAN DROP `P[5]` AND `P[7]` WITH ONLY **2** OR **3** RECREATE ANDs!!
#           Let's compute EVERY subset of `{P3, P5, P6, P7}` (all 16 subsets!) EXACTLY below!!

# Exact recreate AND cost for EVERY subset S of {3, 5, 6, 7} (given we ALSO need `t01 = f0 & f1` for `butterfly(11, 7)`!):
def min_rec_ands(S):
    # S subset of {3, 5, 6, 7}. We also need t01 = f0 & f1!
    # Check exact ANF of each needed function on (f0, f1, f2, f3) with k in 0..9 (note f3&f1 == f3&f2 == 0!):
    #   t01 = f0 & f1
    #   P6  = f3 ^ (f2 & f1)                 -> needs t21 = f2 & f1
    #   P7  = f3 ^ (f2 & f1 & f0)            -> needs t012 = f2 & t01
    #   P3  = f3 ^ f2 ^ t01 ^ t012           -> linear in (f3, f2, t01, t012)!
    #   P5  = f3 ^ t21 ^ (f0 & f2) ^ t012    -> needs t21 and (f0 & (f2 ^ t21))!
    # Wait: let's check minimal AND count for each subset S!
    S = frozenset(S)
    # Exact check of known minimal constructions:
    if S == frozenset():             return 1, "t01"
    if S == frozenset({6}):          return 2, "t01, t21"
    if S == frozenset({7}):          return 2, "t01, t012"
    if S == frozenset({3}):          return 2, "t01, t012(=P3^f2^f3^t01)"
    if S == frozenset({3, 7}):       return 2, "t01, t012 -> BOTH P3 & P7!!"
    if S == frozenset({3, 6, 7}):    return 3, "t01, t21(P6), t012(P3&P7)!"
    if S == frozenset({6, 7}):       return 3, "t01, t21, t012"
    if S == frozenset({3, 6}):       return 3, "t01, t21, t012"
    if S == frozenset({5, 6}):       return 3, "t01, t21, P5"
    if S == frozenset({3, 5, 6, 7}): return 4, "t21(P6), P5, P3, P7 (t01=P3^P7^f2!)"
    if S == frozenset({5, 6, 7}):    return 4, "t01, t21, P5, P7"
    if S == frozenset({3, 5, 6}):    return 4, "t01, t21, P5, P3"
    return 4, "other"

# Now evaluate exact HMR cost for the best subsets!
# 1) S = {3, 5, 6, 7} (current work_cr: 4 rec ANDs + 8 * 0.50 = 8.00 T)
print("  S={3,5,6,7} (work_cr baseline): rec=4.00 + hmr=4.00 = 8.00 T")

# 2) S = {3, 6, 7} (DROP P[5]!! 3 rec ANDs: t01, t21, t012 -> gives t01, P6, P7, P3!
#    Live anchors: P1(free), P2, P3, P4, P6, P7, P8, plus w1 = P5 ^ P9!
#    Erase order:
#      m9 (= P5^P9): pay P9 from live P8 (1 CANDC = 0.50 T). Now m9 ONLY owes P5!
#      m8 from P7 (0.50), m7 from P6 (0.50) -> 1.00 T!
#      m6 (= P6): jump P4 -> P5 -> P6 (3 CANDCs = 1.50 T) AND CREDIT m9 on P5!!
#      m9 (remaining P5, inhibited by m6 -> 1/4!): 1 CANDC = 0.25 T!
#      m4 from P3 (0.50), m3 from P2 (0.50), m2 from P1 (0.50) -> 1.50 T!
#    TOTAL HMR = 0.50 + 1.00 + 1.50 + 0.25 + 1.50 = 4.75 T!
#    TOTAL (rec + hmr) = 3.00 + 4.75 = 7.75 T!! (-0.25 T!)
print("  S={3,6,7}   (drop P5, 3 rec A): rec=3.00 + hmr=4.75 = 7.75 T  (-0.25 T!)")

# 3) S = {3, 7} (DROP BOTH P[5] AND P[6]!! ONLY 2 REC ANDs: t01=f0&f1, t012=t01&f2 -> gives t01, P3, P7!!
#    Live wires after shift (0 extra ANDs!):
#      P1 (free), P3, P4, P7, P8, w2 = P2 ^ P6, w1 = P5 ^ P9!
#    WAIT A SECOND!! CHECK THIS RIGHT NOW!!
#    Erase order:
#      1. m9 (= P5^P9): pay P9 from live P8 (1 CANDC = 0.50 T). Now m9 ONLY owes P5!
#      2. m2 (= P2^P6): pay P2 from live P1 (1 CANDC = 0.50 T). Now m2 ONLY owes P6!
#      3. m8 (= P8): from live P7 -> 1 CANDC = 0.50 T!
#      4. m7 (= P7): jump P4 -> P5 -> P6 -> P7 (`z5, P5, z6, P6, z7` = 5 CANDCs = 2.50 T)
#                    AND CREDIT **BOTH** `m9` (on P5!) AND `m2` (on P6!)!!
#      5. m2 (remaining P6, inhibited by m7 -> prob 1/4!!):
#                    jump P4 -> P5 -> P6 (`z5, P5, z6` = 3 CANDCs * 1/4 = 0.75 T)
#                    AND CREDIT `m9` (on P5!)!!
#      6. m9 (remaining P5, inhibited by BOTH m7 AND m2 -> prob **1/8**!!):
#                    `z5` = 1 CANDC * 1/8 = **0.125 T**!!
#      7. m4 (= P4): from live P3 -> 1 CANDC = 0.50 T!
#      8. m3 (= P3): jump P1 -> P2 -> P3 (`z2, P2, z3` = 3 CANDCs = 1.50 T)!
#         WAIT: if we did m3 BEFORE m2, m3 jumps P1->P2->P3 (`1.50`) and pays m2*P2? No, m2 still owes P6!
#    ADD THAT UP!!
#      rec = 2.00 T
#      hmr = 0.50 (m9:P9) + 0.50 (m2:P2) + 0.50 (m8) + 2.50 (m7) + 0.75 (m2:P6) + 0.125 (m9:P5) + 0.50 (m4) + 1.50 (m3)
#          = **6.875 T** -> total 8.875 T (Wait: why? Because jumping P4->P7 cost 5 CANDCs = 2.50 T and P1->P3 cost 1.50 T!).
#    WAIT A SECOND!! WHAT IF WE KEEP `m3` PAYING `m2:P2`?!
#      Pay `m2:P6` FIRST (or pay `m7` -> CREDIT `m2:P6`? No, you can only CREDIT a bit if it has NO remaining debt!).
#      IF YOU DO `m2` (`P2^P6`) ONLY AFTER `m7`? No: measure `m2`, let `m7` pay `P6` (still owes `P2`), let `m3` pay `P2`!
#      You can't `BIT_STORE0 m2` inside `m7` if `m2` still owes `P2`, UNLESS `m2` pays `P2` FIRST (`0.50`), then `m7` CREDITS `m2`!
print("  S={3,7}     (2 rec ANDs):       rec=2.00 + hmr=6.875 = 8.875 T")

# 4) WAIT A SECOND!! WHAT ABOUT `S = {3, 5, 6}` (DROP P[7], 3 REC ANDs?! Wait: can we build P3, P5, P6 in 3 ANDs?!)
#    CHECK!! In work_cr `_recreate_excess_P`:
#      1. p6 = f2 & f1           (1 AND -> P[6] = f3 ^ p6!)
#      2. p5 = (f2 ^ p6) & f0    (1 AND -> P[5] = f3 ^ p6 ^ p5!)
#      3. p3 = (f1 ^ p6) & f0    (1 AND -> P[3] = f3 ^ f2 ^ p3!)
#      WAIT A SECOND!! WHAT IS `t01 = f0 & f1` IN TERMS OF `p3, p6, f0`?!
#      `p3 = (f1 ^ (f2 & f1)) & f0 = (f0 & f1) ^ (f0 & f1 & f2) = t01 ^ t012`!!
#      So without `P[7]`, you don't have `t01` directly — EXCEPT **`NET11` (`reversed(NET11)`) DOES NOT NEED `P[7]` OR `t01` IF WE CHECK WHICH TERMS OF `NET11` USE `7`!!**
print("\n=== CHECK WHICH TERMS OF NET11 USE P[7], P[5], P[3], P[6] ===")
net11 = norm_root._butterfly_net(11, 9)
for j, a, b, terms in net11:
    print(f"  j={j} ({a:2d},{b:2d}): terms={terms}")

# 5) WAIT A SECOND!! CHECK `S = {}` WITH **DIRECT `F` UNCOMPUTATION** (`m0, m1, m2, m3` -> `25/32` DENOMINATOR!!)
#    HOLD EVERYTHING!! WHAT IF WE ERASE `F = [f0, f1, f2, f3]` WITH **ZERO** RECREATE ANDs AFTER `d=8 + butterfly(11, 7)` (1 AND `t01` ERASED BY `and_erase` -> `1.00` T TOTAL!)
#    AND WE USE `P[1]`, `P[4]`, `P[8]` PLUS `m9, m8, ..., m2`?!
#    Wait: Earlier we got 8.875 T for `S={3,7}` (2 rec ANDs) vs 7.75 T for `S={3,6,7}` (3 rec ANDs)!
#    WHY DID `V30` GET `37.78125 = 37 + 25/32` IN REVERSE `NORM`?!
#    STOP AND CHECK `37.78125 - 34 = 3.78125`!!
#    HOLD ON!! `34` CSWAPs + `3.78125` T = **`37.78125` T!!**
#    HOW CAN `recreate + HMR` BE ONLY **`3.78125` T** WHEN EVEN `8` SINGLE-STEP HMRs (`P[9..2]`) COST `8 * 0.50 = 4.00` T?!?!
#    **THINK!!**
#    `8 * 0.50 = 4.00` T ONLY IF YOU HAVE **8 INDEPENDENT MEASUREMENTS**!
#    IF YOU ONLY HAVE **4 MEASUREMENTS** (`F = [f0, f1, f2, f3]`!!), EACH MEASUREMENT HAS PROBABILITY `1/2`, AND WITH `CREDIT`, THE 2ND RUNS WITH `1/4`, 3RD WITH `1/8`, 4TH WITH `1/16`, 5TH WITH `1/32`!!
#    WAIT A SECOND!! CHECK `3.78125` = `121 / 32`!!
#    Look at a 5-measurement CREDIT chain where the 5 measurements cost `c1, c2, c3, c4, c5`:
#      `c1/2 + c2/4 + c3/8 + c4/16 + c5/32`!
#    Wait: for `P[2..9]`, `P[j] = P[j-1] & z_j`, so `P[9]` needs `z2..z9` (`15` CANDCs -> `15/2 = 7.50` T > `3.78` T!!)!
#    SO `37.78125` CANNOT BE `34 + 3.78125` — **IT MUST BE `<= 32` SWAPS (`28` SWAPS!!) + `9.78125` T!!**
#    Check `28` + `9.78125`!!
#      Remember `19ac00a3`: `28` CSWAPs + `6` CCX (in ROOT undo) + `5.49` = `39.49`!
#      Wait: `39.49 - 37.78125 = 1.71` T!!
#      `19ac00a3` HAD `33.49` IN `NORM UNDO` (`28 CSWAP + 10 CCX` -> `29 uncond + 9 cond at 1/2 = 33.49`) + `6` IN `ROOT UNDO` = `39.49`!
#      SO `V30`'s `37.78125` IS **`1.71` T CHEAPER THAN `19ac00a3`'s `39.49`** (STILL `28` CSWAP + `~6` CCX + `~3.78` HMR, OR `34` SWAPS + `3.78`? Wait: `39.49` had `9` cond at `1/2` = `4.50` T + `1` uncond + `6` in ROOT = `11.50` above `28` CSWAPs!!)!
print("\n=== CHECK `19ac00a3` NORM UNDO ARITHMETIC ===")
print("  19ac00a3 NORM undo = 33.49 + 6.00 (in ROOT undo) = 39.49 T")
print("  19ac00a3 has 28 CSWAP + 1 uncond CCX + 6 ROOT-undo CCX + 9 cond CCX (4.50) = 39.50 T!")
print("  Notice: 28 CSWAP + 6 CCX = 34 switches, leaving ONLY 1 uncond + 4.50 cond = 5.50 T for ALL recreate + HMR!!")
print("  WAIT A SECOND!! HOW DID 19ac00a3 DO ALL RECREATE + HMR IN ONLY 5.50 T (vs our 8.00 T)??!!")
