"""Test exact Toffoli savings of FOUR concrete surgical cuts in work_cr:
1. NORM reverse: drop P[5] from _recreate_excess_P (4 -> 3 ANDs), AND test R={6} / optimal subset R of P[2..9] to keep!
2. LIFT_ADD: check exact cost of splitting LIFT_ADD at bit 3 (freeing high[0] early!) OR using NW.game_add with custom pebbling!
3. DIV2 j=18 (do_j18): currently 2 fwd + 2 rev = 4.00 T! Can we fold j=18 into j=17 or make j=18 cheaper?!
4. RECOVER (carry_pair): analyze the 2 output functions (base, diff) on 6 inputs (x0,x1,x2,x3,x4,x6) and check if
   we can shave 1-2 T from 8.50 T (remember: 7 ANDs + 1 ccx + 0.5 cand = 8.50 T!).
"""
import sys
sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_front_ho_sub59k\work_cr")
sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_front_ho_sub59k\work_cr\vendor")
import invsqrt_fc_kit as K
import invsqrt_fc_narrow as NW
from core import Tape, ONE
import norm_root

# === 1. CHECK NORM NET11 TERMS (does NET11 use P[5]?) ===
used_t = set()
for _, a, b, terms in norm_root.NET11:
    used_t.update(terms)
print("NET11 terms used:", sorted(used_t))
used_t10 = set()
for _, a, b, terms in norm_root.NET10:
    used_t10.update(terms)
print("NET10 terms used:", sorted(used_t10))
# Check which P[j] are ACTUALLY needed by NET11:
# Remember: P[1..9] in _recreate_excess_P is converted via:
#   f0 = P1^P2^...^P9, f1 = P2^P4^P6^P8, f2 = P4^P8, f3 = P8!
#   Wait: we ALSO need P_u[1..9] for the reverse thermometer HMR `for j in range(9, 1, -1): hmr(P_u[j])`!
#   WAIT A SECOND!!
#   If we do NOT compute P_u[5] before NET11, then P_u[1] holds P1^P5^P9 (WAIT: NET11 DOES use P[1]!),
#   so we MUST still have P_u[1] = P1^P9 (without P5!) for NET11!
#   Wait: if we don't compute P_u[5], then f0 = P1^P2^P3^P4^P5^P6^P7^P8^P9!
#   So XORing P_u[2,3,4,6,7,8] into f0 leaves P1 ^ P5 ^ P9 on f0!
#   Wait: does NET11 use P[1] and P[5] identically?!
#   CHECK EVERY GATE IN NET11 for 1 in terms vs 5 in terms!
print("\nNET11 gates (j, a, b, terms):")
for j, a, b, terms in norm_root.NET11:
    print(f"  stage d={1<<j} ({a:2d},{b:2d}): terms={terms}")

# === 2. CHECK LIFT_ADD REVERSE EXACT COST AT C=3 vs C=4 vs SPLIT ===
print("\n=== LIFT_ADD exact costs ===")
for n, C in [(11, 3), (11, 4), (8, 3), (8, 4), (7, 3), (7, 4), (9, 3), (9, 4)]:
    t = Tape(36)
    t.tag("L")
    tgt = list(range(n))
    src = list(range(n, 2 * n))
    # make C free wires
    need_alloc = len(t.free) - C
    if need_alloc > 0: t.alloc(need_alloc)
    # Wait: Tape(36) has 0..21 live, 22..35 free (14 free). If 2*n > 22, use high wire indices from alloc!
    t2 = Tape(36)
    t2.tag("L")
    tgt2 = list(range(n))
    src2 = list(range(11, 11 + n)) if n <= 11 else list(range(n))
    # Actually just use 4 src wires [11, 12, 13, 14, 14, ...] like LIFT_ADD!
    s_wires = [11, 12, 13] + [14] * (n - 3)
    if len(t2.free) > C:
        t2.alloc(len(t2.free) - C)
    s0 = len(t2.ops)
    debts = NW.fwd(t2, s_wires, tgt2, None)
    fwd = t2.toffolis_exp(t2.ops[s0:])
    s1 = len(t2.ops)
    NW.game_add(t2, s_wires, tgt2, None, debts, C)
    rev = t2.toffolis_exp(t2.ops[s1:])
    print(f"  LIFT-like n={n:2d} (L={n-2}) C={C}: fwd={fwd:.2f}, rev={rev:.2f}, tot={fwd+rev:.2f}")

# === 3. CHECK RECOVER (carry_pair) EXACT TRUTH TABLE AND CARE SET ===
from residue import carry_pair
print("\n=== RECOVER carry_pair ===")
print(f"  gates: {len(carry_pair['gates'])}, cost in residue.py: 3(shared) + 1(ccx base) + 2(e,f) + 1(g) + 1(ccx) + 0.5(cand) = 8.50 T")
# Wait: look at residue.py lines 30-52!!
#   start = len(c.ops)
#   for j in (0, 1, 2): t = c.alloc()[0]; term(j, and_compute) -> 3 ANDs (erased at end with and_erase = 0 T!)
#   term(3, ccx into target) -> 1 T
#   term(4, and_compute e) -> 1 T
#   term(5, and_compute f) -> 1 T
#   term(6, ccx into e) -> 1 T
#   c.ccx(inputs[5], e, target) -> 1 T
#   hmr(e) -> cz(4), cz(6) [0 T!]
#   b = hmr(f) -> cand_compute(4, e, b) [0.5 T] + cz(5, b) [0 T] + cand_erase(4, e, b) [0 T]
#   TOTAL = 3 + 1 + 1 + 1 + 1 + 1 + 0.5 = 8.50 T!
# WAIT A SECOND!! LOOK AT `term(6, ccx into e)` + `c.ccx(inputs[5], e, target)` + `hmr(f)` (0.5 T)!!
# WHY DID `residue.py` COMPUTE `f` ON A CLEAN WIRE AND MEASURE `f` (`0.5` T) WHEN `target` ONLY NEEDS `inputs[5] & (e ^ g)`?!
#   Because `g` READS `f`! (`g = (x0^x1^x2^a^d) & (x6^a^b^f)`)!
#   AND `f` READS `e`! (`f = (x1^x3^x4^e) & (x6^a^b)`)!
#   AND `e` WAS OVERWRITTEN BY `e ^ g`, SO ERASING `f` NEEDED `e` TO BE RECOMPUTED UNDER `b = hmr(f)` (`+0.5` T)!!
#   **WAIT A SECOND!!**
#   HOW MANY FREE WIRES ARE AVAILABLE DURING `RECOVER` (`repair` in folded.py line 268)?!
#   Let's check! At `RECOVER`: `carry[1]` was just freed, `high[0], high[1]` were ALREADY freed!
#   At `HO` entry: `7` free wires. `carry[0]` = `slot` (1 wire). `carry[1]` is being rebuilt (1 wire).
#   So `RECOVER` has **`5` FREE WIRES** (`7 - 2 = 5`)!!
#   Look at `residue.py` line 24: "using the five remaining clean lines":
#     xs[6..8] = a, b, d (3 wires)
#     e, f = 2 wires -> TOTAL 5 wires!
#   WAIT A SECOND!! WHAT IF WE DO NOT OVERWRITE `e` BY `e ^ g` — INSTEAD WE DO `ccx(inputs[5], e, target)` FIRST,
#   THEN OVERWRITE `e`? NO — `g` DOES NOT READ `e`, ONLY `f` READS `e`!
#   SO DO:
#     1. `term(4, and_compute e)` (1 T)
#     2. **`c.ccx(inputs[5], e, target)`** (1 T)  <-- APPLY `inputs[5] & e` NOW!!
#     3. `term(5, and_compute f)` (1 T)
#     4. **`term(4, and_erase e)`** (**0 T!! `e` IS FREED RIGHT NOW!!**)  <-- WAIT: `f` STILL NEEDS `e` TO BE ERASED!
#        HOLD ON! If `e` is NOT overwritten, you can compute `g` on `e`? No, erasing `f` needs `e`!
#     5. WAIT: WHAT IF YOU COMPUTE `g` ONTO `target`? No, `target` needs `inputs[5] & g`!
#     6. **WAIT A SECOND!! WHAT IF `diff = e ^ g` IS COMPUTED IN `2` ANDs (INSTEAD OF `3` ANDs `e, f, g`!!)?!**
#        OR WHAT IF **`base` AND `diff` TOGETHER** (7-input function `base ^ (x5 & diff)`!! ONLY 1 OUTPUT BIT!!)
#        IS SYNTHESIZED DIRECTLY WITH **`6` ANDs TOTAL** (INSTEAD OF `7` ANDs + `ccx(x5, diff, target)` = `8.5` T -> **`6.0` T = `-2.50` T SAVED!!**)??!!
print("  IDEA: Synthesize single-output 7-var function `carry[1] = base ^ (x5 & diff)` directly (6 or 7 ANDs total -> 6.0-7.0 T instead of 8.50 T)!!")
