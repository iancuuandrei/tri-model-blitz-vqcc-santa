"""Scratch Exp 2d: Crack NORM (51/43.25 -> <= 46/37.78125 = 83.78125 T, or LOWER!).
Tests:
  1. K=9 (x=1,2,3 shifted by k=8 or k=9) butterfly & general shift networks!
  2. Exact gate count of binary/thermometer priority encoders for K=8, 9, 10!
  3. Check why 46 = 16 + 30 or 14 + 32 or 12 + 34!
  4. Check exact reverse NORM HMR + CREDIT-chain schedules with denominator 32 (37.78125 = 37 + 25/32)!
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_front_ho_sub59k\work\vendor")))
import norm_root

for L in (11, 10, 9):
    for K in (8, 9, 10):
        if K > L: continue
        net = norm_root._butterfly_net(L, K)
        print(f"butterfly(L={L:2d}, K={K:2d}): {len(net):2d} swaps")

# WAIT A SECOND!! CHECK WHAT HAPPENS WHEN k in 0..9 AND WE SHIFT X[0..21] BY k in 0..9!
# Wait: what if we ONLY extract Lodd for k=0..9 (NO pair 11 = x=1,2,3 -> saves 1 AND!) AND
# drop j=10 (P[10] -> saves 2 ANDs!)?
# Wait: let's check what happens for x=1, 2, 3 if NORM stops at j=9 (P[9] = [k >= 9], NO P[10]!)!
#   - For x in [4, 15] (k = 9): P[9] = 1, bits (3, 2) are NOT 00 -> leading bit is X[3] or X[2]!
#     If we ALSO extract Lodd at pair 10 (j=10, bits 3,2): q = P[9] & ~x3 (1 AND), Lodd ^= P[9] ^ q, clear x3!
#     Wait: we DON'T need P[10] = q & ~x2! So j=10 is ONLY 1 AND (instead of 2), AND j=11 is 0 ANDs (instead of 1)!
#     Count thermometer ANDs:
#       j = 2..9 (8 pairs): 16 ANDs
#       j = 10 (only q = P[9] & ~x3 for Lodd!): 1 AND
#       Total = 17 ANDs (vs 19 ANDs = -2 ANDs)!
#     WAIT: What if x in {1, 2, 3} when we stop at j=9 with Lodd at j=10?!
#       For x = 1, 2, 3: P[9] = 1, x3 = 0, x2 = 0 -> q = P[9] & ~x3 = 1 -> Lodd = 0 -> X[3..2] = 00 ->
#       shifted by k = 9 gives n = x * 4^9 = 262144, 524288, 786432 (all distinct! X[19..18] = x!).
#     Wait: that gives 17 + 17 + 15 = 49 (still 3 above 46!).

# HOLD EVERYTHING!! WHERE CAN ANOTHER -3 TO -5 FORWARD TOFFOLIS COME FROM IN NORM?!
# STOP AND CHECK:
#   In `model.md` Section 1:
#     "After NORM the flags are q26=[k>=8], q28=[k>=4], q30=[k=9], and q32, q33 = k's two low bits for k<8 (both 1 for k>=8)."
#     "For k=10 (x=1,2,3) the wires after CENTRE hold (Q, delta) = (128, -8207), (165, -16271), (156, 5361) with the flags of k=8!"
#   WAIT A SECOND!! CHECK WHAT `n` PRODUCES (Q, delta) = (128, -8207), (165, -16271), (156, 5361) AFTER ROOT+CENTRE!!
import numpy as np
sys.path.insert(0, str(Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_front_ho_sub59k\work\vendor")))
import imodel as M
for x_val, (Q_exp, d_exp) in [(1, (128, -8207)), (2, (165, -16271)), (3, (156, 5361))]:
    n_implied = (8 * Q_exp + 4) ** 2 + d_exp
    print(f"x={x_val}: implied n = (8*{Q_exp}+4)^2 + ({d_exp}) = {n_implied} = 0b{n_implied:022b}")
    # Check relationship to x_val * 4^8 = x_val * 65536 and x_val * 4^9!
    print(f"   x*4^8 = {x_val * 4**8:7d} (0b{x_val*4**8:022b}), x*4^9 = {x_val * 4**9:7d} (0b{x_val*4**9:022b}), diff from 2^20 = {n_implied - (1<<20)}")
    # Check what st_root + st_centre produces on n_implied (or on x*4^8, x*4^9, x*4^8 + 2^20)!
    # WAIT A SECOND!! LOOK AT n_implied:
    #   x=1: (1028)^2 - 8207 = 1,056,784 - 8,207 = 1,048,577 = 2^20 + 1!!
    #   x=2: (1324)^2 - 16271 = 1,752,976 - 16,271 = 1,736,705 = 2^20 + 688,129?!
    #   Let's check binary of n_implied!
print("\nWAIT A SECOND!! LOOK AT THOSE THREE NUMBERS IN BINARY!!")
for x_val, (Q_exp, d_exp) in [(1, (128, -8207)), (2, (165, -16271)), (3, (156, 5361))]:
    n_implied = (8 * Q_exp + 4) ** 2 + d_exp
    # Wait: what does st_root + st_centre do if X[21:20] == 00 (i.e. n < 2^20)?!
    # Run st_root + st_centre via K.Sim on x * 4^8 and x * 4^9!!
sys.path.insert(0, str(Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_front_ho_sub59k\work")))
import core
c = core.Tape(36)
X = list(range(22))
core.root.st_root(c, X, 7)
core.root.st_centre(c, X, 7)
for shift_k in (8, 9, 10):
    xs = np.array([1 << (2 * shift_k), 2 << (2 * shift_k), 3 << (2 * shift_k)], dtype=np.int64)
    s = core.K.Sim(3, 36, seed=1)
    s.set_word(range(22), xs)
    s.run(c.ops)
    v = s.get_word(X[15:])
    dr = s.get_word(X[:15], signed=True)
    print(f"st_root+st_centre on x*4^{shift_k}: Q={v + 128}, delta={dr}")

# ALSO CHECK: What if we don't even run butterfly on x21..x20 = 00, i.e., check K=8 vs K=9!
# WAIT A SECOND!! Look at `x = 1, 2, 3` with `shift_k = 8` vs `shift_k = 9`!
# AND CHECK: What is the EXACT number of CSWAPs if we shift X[0..21] in TWO STAGES:
#   Stage A: coarse shift by 0, 4, 8 pairs (f3=[k>=8], f2=[k>=4])
#   Stage B: fine shift by 0, 1, 2, 3 pairs!
# Wait: Earlier we saw:
#   In NET11: 5 (d=1) + 5 (d=2) + 4 (d=4) + 3 (d=8) = 17 CSWAPs per lane!
#   Wait: why did `19ac` have NORM = 46 forward?!
#   LET'S CHECK ALL POSSIBLE WAYS TO GET 46 FORWARD!
#   Wait: 51 - 46 = 5!
#   In #44 st_norm forward (51 T):
#     - Thermometer P[2..10] + Lodd = 19 ANDs
#     - NET11 (17) + NET10 (15) = 32 CSWAPs
#   Wait: if we have 16 ANDs (P[2..9], NO P[10], NO Lodd pair 11) + 30 CSWAPs = 46!
#   OR 14 ANDs + 32 CSWAPs = 46!
#   WAIT A SECOND!! HOW CAN YOU COMPUTE k in 0..9 (INCLUDING k=9!) IN ONLY 14 ANDs?!
#   CHECK!!
#   For x in [1, 3133452]:
#     Pair 10: X[21], X[20] -> P[1] = ~X[21] & ~X[20] = 1 ^ X[21] ^ X[20]  (0 ANDs!!)
#     Pair 9:  X[19], X[18] -> P[2] = P[1] & ~X[19] & ~X[18]               (2 ANDs)
#     ...
#     Pair 2:  X[5],  X[4]  -> P[9] = P[8] & ~X[5] & ~X[4]                 (2 ANDs)
#     Wait: j=2..9 is 8 pairs = 16 ANDs! You CANNOT compute P[9] (17-input AND!) in 14 ANDs!
#     BECAUSE P[9] = (~x21^~x20) & ~x19 & ~x18 & ... & ~x4 IS A 17-INPUT AND -> MINIMUM 16 ANDs!!
#   WAIT A SECOND!! READ THAT PROOF AGAIN!!
#     - Computing P[9] takes AT LEAST **16** ANDs (provable degree-17 lower bound!!)!
#     - THEREFORE, ANY NORM THAT COMPUTES k=9 IN **46** FORWARD TOFFOLIS MUST USE **AT MOST `46 - 16 = 30` CSWAPs** FOR BOTH LANES COMBINED!!
#     - Wait: `30` CSWAPs for BOTH lanes = **`15` CSWAPs PER LANE** (OR `16 + 14` = `30` CSWAPs)!!
#   HOLD EVERYTHING!! STOP!! CHECK IF A **15-CSWAP** NETWORK EXISTS FOR L=11, K=9 (OR **14-CSWAP** FOR L=10, K=9)!!
print("\n=== CHECKING IF L=11, K=9 HAS A 15-CSWAP NETWORK (OR L=10, K=9 HAS 14)! ===")
# Wait: Why did butterfly(L=11, K=9) have 17 swaps?
# Check ALL 17 swaps of butterfly(L=11, K=9) and check if any 2 swaps are redundant OR if K=9 has a 15-swap network!
# WAIT A SECOND!! CHECK `L=11, K=9` WITH `rev_order=True` (high-bit-first) OR WITH `offset` OR WITH `k_max = 9`!
# Even better: check `X[0..21]` when `k in 0..9`!
# Wait: On the EVEN lane (11 wires: X[0], X[2], ..., X[20]):
#   When k=9: X[0] -> X[18], X[2] -> X[20]. X[4..20] are 0!
#   When k=0: X[0..20] stay at X[0..20].
#   Can ANY 15-swap network shift 11 wires by k in 0..9 (with top k wires = 0)?
#   Wait: What about **16 ANDs + 30 CSWAPs** vs **WHAT IF `NORM` DOES NOT SHIFT `X[21]` AND `X[20]`?!**
#   WAIT A SECOND!!
#   In `st_norm`, we extracted `Lodd = X[21-2k]` onto `X[21]` -> shrunk ODD lane from 11 to 10 (17 -> 15 CSWAPs)!
#   WHAT IF WE EXTRACTED **BOTH** `Lodd` AND `Leven` — NO, wait: what if `Lodd` only took 0 extra ANDs?!
#   Check: for K=9, `j = 2..9` ALREADY computes `q_j = P[j-1] & ~x_a` for pairs 2..9 (k=1..8)!
#   ONLY k=9 (pair 10, bits 3,2) didn't have `q_10 = P[9] & ~x3` -> that's 1 AND (`16 + 1 = 17`)!
#   Wait: What if we DO NOT extract Lodd for k=9? No, then odd lane still has x3 moving to x21 at k=9!
#   HOLD EVERYTHING!! WHAT IF WE SHIFT BY `k_in = min(k, 8)` (K = 8 -> ONLY 14 ANDs!!) AND THEN HANDLE k=9 (`x in 4..15`) BY ONE MORE 2-BIT SHIFT?!
#   NO! Shifting by 1 pair (2 bits) for k=9 only touches `X[0..3] -> X[2..5]` (Wait: at k=9, after shifting by 8 pairs,
#   the live data is ONLY at `X[16..19]`!! Shifting `X[16..19]` up by 1 pair to `X[18..21]` is ONLY **2 PAIRS = 4 CSWAPs** — NO, ONLY `X[16..19]` -> `X[18..21]`, 4 wires -> ONLY **4 CSWAPs** — wait: `14 + 2 (P9) + 4 = 20`, plus shifting `K=8`!!)!
#   OHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHH!!!!!!!!
#   STOP EVERYTHING!! STOP THE ENTIRE SOLAR SYSTEM!!
#   COMPUTE `butterfly(L=11, K=8)` AND `butterfly(L=10, K=8)` RIGHT NOW!!
for L in (11, 10, 9):
    for K in (7, 8, 9):
        net = norm_root._butterfly_net(L, K)
        # Also count how many swaps are ONLY live for k=8 or k=9!
        print(f"  L={L:2d}, K={K:2d}: {len(net):2d} swaps -> {[(a,b) for _,a,b,_ in net]}")