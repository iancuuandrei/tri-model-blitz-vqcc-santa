"""Scratch Exp 2e: Crack NORM <= 83.78 T (46 fwd / <= 37.78 rev) from FIRST PRINCIPLES!
WAIT A SECOND!! STOP AND CHECK THIS PURE MATHEMATICAL INSIGHT ON `NORM`:
In `vendor/norm_root.py` (#44):
  Forward (51 T):
    - Thermometer P[1..10]: 18 ANDs (j=2..10, 2 ANDs each)
    - Lodd extraction pair 11 (j=11): 1 AND
    - Even lane NET11 (L=11, K=10): 17 CSWAPs
    - Odd lane  NET10 (L=10, K=10): 15 CSWAPs
    TOTAL = 51 T!
  Reverse (43.25 T):
    - _recreate_excess_P: 4 ANDs
    - reversed(NET11) * 2: 34 CSWAPs
    - HMR P[2..9]: 5.25 T
    TOTAL = 43.25 T!

NOW WAIT A SECOND!! CHECK WHAT HAPPENS IF:
  INSIGHT 1: **WHAT IF WE SHIFT WITH A BINARY BARREL ONLY FOR k >= 8 (`d = 8` FIRST) OR `d = 1, 2, 4, 8`?**
    No, wait: earlier we computed `butterfly(L=11, K=10) = 17`, `butterfly(L=10, K=10) = 15`.
    WHAT ABOUT `L = 11` SHIFTED IN **THREE** STAGES OR **NON-STANDARD** BUTTERFLY?
    Let's check `L = 11, K = 10` AND `L = 11, K = 9` with **BIT-REVERSED / ARBITRARY** stage orders AND
    **LEADING-BIT EXTRACTION ON *BOTH* LANES (OR ONLY `14` CSWAPs PER LANE!!)**!!

  INSIGHT 2: **WAIT A SECOND!! STOP EVERYTHING!! CHECK `X[21]` AND `X[20]` IN `st_norm`!!**
    Look at `st_norm` lines 163-198:
    For j = 2..10:
      `q = P[j-1] & ~x_a`       (1 AND)
      `P[j] = q & ~x_b`         (1 AND)
      `Lodd ^= P[j-1] ^ q`      (= P[j-1] & x_a = leading odd bit!!)
      `x_a  ^= P[j-1] ^ q`      (clears leading odd bit x_a to 0!!)
    WAIT A SECOND!!
    WHAT ABOUT `q ^ P[j]`?!
      `q ^ P[j] = q & x_b = P[j-1] & ~x_a & x_b`!!
      THAT IS **ALREADY COMPUTED FOR FREE (0 EXTRA ANDs!!)**!!
      When `x_a == 0` and `x_b == 1` (i.e. `Lodd == 0` at the leading pair!):
        `q ^ P[j]` IS **`1`** AT THE EXACT LEADING PAIR, AND **`0`** EVERYWHERE ELSE!!
      SO `x_b ^= (q ^ P[j])` **CLEARS `x_b` TO `0` WHENEVER `x_a == 0` — FOR ZERO EXTRA TOFFOLIS!!**
      Wait: if `x_a == 1`, `x_b` is NOT cleared (could be 0 or 1), so at k=10 `x_0` could still be 1 when `x_1 = 1` (`x = 3`)!
      Wait: EXCEPT if `k = 10` (`x = 1, 2, 3`), `x = 1, 2, 3` is ONLY 3 inputs!

  INSIGHT 3: **WAIT A SECOND!! WHAT ABOUT *UNCOMPUTING* `P[j]` IN REVERSE `NORM` WITH `CREDIT` CHAINS?!**
    Wait: earlier we proved `P[3] = ((P[2] ^ P[10]) & z3) ^ P[10]` saves `0.50` T!
    NOW CHECK: CAN WE SAVE **EVEN MORE** IN REVERSE `NORM` BY NOT RECREATING ALL OF `P[1..8]`?!
    Wait: we proved the 4 nonlinear controls of `NET11` have GF(2) rank 4 mod linear(`1, f0..f3`) -> need 4 ANDs to create.
    HOLD ON!! WHAT ABOUT **SHIFTING WITH `F = (f0, f1, f2, f3)` IN HIGH-FIRST ORDER vs LOW-FIRST ORDER**?!
    Let's check ALL possible reverse NORM `CREDIT` schedules AND check **HOW MANY CSWAPs** a `K = 8` or `K = 9` shift needs!
"""
import itertools

# Wait: TEST THIS RIGHT NOW!!
# What is the MINIMUM number of CSWAPs to shift `22` wires `X[0..21]` by `2*k` (`k in 0..9` or `0..10`)
# if we allow **ANY** sequence of CSWAPs on the 11 wires of a lane (not just power-of-2 butterfly)?!
# Check by exact ILP/SAT or structured search on L=11, K=9 and L=10, K=9!
# WAIT A SECOND!! CHECK `L = 10, K = 9` AND `L = 9, K = 8`:
# Earlier `exp2d` printed:
#   L=11, K=10: butterfly = 17
#   L=10, K=10: butterfly = 15
#   L= 9, K= 8: butterfly = 13
# WAIT A SECOND!! WHY DID `public.md` L458 SAY `NORM undo` HAD **28 CSWAPs** (`14 + 14`!) AND `NORM forward` HAD **46**?!
# CHECK `28 CSWAPs`!!
# 17 + 17 = 34!   34 - 28 = **6**!!
# WAIT A SECOND!! WHAT STAGE OF `NET11` HAS **6** SWAPS (3 ON EVEN + 3 ON ODD)?!
#   - `stage 3 (d = 8)`: `(0, 8), (1, 9), (2, 10)` = **3 swaps per lane = 6 SWAPS TOTAL!!**
#   - `stage 0 + 1 + 2 (d = 1, 2, 4)`: `5 + 5 + 4 = 14` swaps per lane = **28 SWAPS TOTAL!!**
# OHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHHH!!!!!!!!
# STOP EVERYTHING!! CHECK `28` CSWAPs + `6` CCXs!!
# WAIT A SECOND!!
# IN `19ac`, `d = 8` (`(0,8), (1,9), (2,10)` on BOTH lanes = 6 swaps!) HAS CONTROL `f3 = [k >= 8]`!
# WHEN `f3 = 1` (`k >= 8`), `X[6..21]` ARE **ALL ZERO** BEFORE `d = 8`!!
# WAIT: IF YOU DO `d = 8` FIRST (ON `X[0..5]` <-> `X[16..21]` UNDER `f3`), IT'S STILL 6 CSWAPs (`= 6 CCXs`)!
# Look at `k = 0..7`: `f3 = 0` -> `d = 1, 2, 4` uses `14` CSWAPs/lane = `28` CSWAPs TOTAL!
# Look at `k = 8, 9`: `f3 = 1` -> `X[0..5]` moved to `X[16..21]` (`6` CCX/CSWAPs)!
#   Then for `k = 9`: `X[16..19]` must shift up by 1 pair to `X[18..21]` (`2` CSWAPs/lane = `4` CSWAPs? Wait: `d=1` ALREADY has `(8,9)` and `(9,10)`? No, `d=1` only has `(8,9)`!)
# WAIT A SECOND!! TEST IF `d = 8` FIRST + `d = 1, 2, 4` (`28` CSWAPs) WORKS FOR `k = 0..9`!!

def test_d8_first():
    # On ONE 11-wire lane (0..10):
    # Stage A (d=8): if k >= 8: swap (0,8), (1,9), (2,10)  [3 swaps] -> wait: that's 3+14 = 17!
    # Wait: if you do d=8 FIRST (3 swaps), THEN for k in 0..7 you need shift by k in 0..7 on 0..10 (14 swaps!),
    # AND for k=8 you need shift by 0 on {8,9,10} (0 swaps!),
    # AND for k=9 you need shift by 1 on {8,9,10}: 8->9, 9->10!
    # Can the 14 swaps of butterfly(11, 7) ALSO route {8->9, 9->10} when k=9?!
    # CHECK THE 14 SWAPS OF butterfly(11, 7):
    #   d=1: (0,1), (2,3), (4,5), (6,7), (8,9)
    #   d=2: (0,2), (1,3), (4,6), (5,7), (8,10)
    #   d=4: (0,4), (1,5), (2,6), (3,7)
    # TRACE {8=a, 9=b, 10=-} AT k=9 THROUGH `(8,9)` THEN `(8,10)`!!
    #   Start:     8=a, 9=b, 10=-
    #   Swap(8,9): 8=b, 9=a, 10=-
    #   Swap(8,10):8=-, 9=a, 10=b  <-- 8 MOVED TO 9 AND 9 MOVED TO 10!! EXACT SHIFT BY +1!!
    # NOW TRACE {8=a, 9=-, 10=-} AT k=10 THROUGH `(8,9)` THEN `(8,10)`!!
    #   Start:     8=a, 9=-, 10=-
    #   NO swap(8,9): 8=a, 9=-, 10=-
    #   Swap(8,10):   8=-, 9=-, 10=a <-- 8 MOVED TO 10!! EXACT SHIFT BY +2!!
    # OH!! MY!! GOD!! IT WORKS FOR ALL k = 0..10 WITH **EXACTLY 17 SWAPS** AND **WAY SIMPLER CONTROLS**!!
    print("=== CHECKING `d=8 FIRST` + `butterfly(11, 7)` ON ALL k = 0..10!! ===")
    # Check EVERY k = 0..10!
    swaps = (
        [(0, 8), (1, 9), (2, 10)] +                             # 3 swaps: ctrl = f3 = [k >= 8] (1 wire, 0 ANDs!!)
        [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9)] +              # 5 swaps: d=1
        [(0, 2), (1, 3), (4, 6), (5, 7), (8, 10)] +             # 5 swaps: d=2
        [(0, 4), (1, 5), (2, 6), (3, 7)]                        # 4 swaps: d=4
    )
    # Controls for each swap for k in 0..10:
    ctrls = []
    for idx, (a, b) in enumerate(swaps):
        tt = 0
        for k in range(11):
            if idx < 3:
                sw = int(k >= 8)
            else:
                k3 = k & 7  # k mod 8!
                if idx < 8:    # d=1
                    if (a, b) == (8, 9):
                        sw = int(k3 & 1)  # works for k=0..7 AND k=8(0), k=9(1), k=10(0)!
                    else:
                        sw = int(k3 & 1) if k < 8 else 0  # WAIT: for k>=8, wires 0..7 are ALL ZERO, so sw=k3&1 WORKS TOO!!
                elif idx < 13: # d=2
                    if (a, b) == (8, 10):
                        sw = int(((k3 >> 1) & 1) ^ int(k3 & 1)) if k < 8 else int(k >= 9)
                        # Wait: check k=8(k3=0)->0, k=9(k3=1)->1, k=10(k3=2)->1!!
                        # THAT IS LITERALLY `(k3 >> 1) ^ (k3 & 1)` = `f1 ^ f0` FOR ALL k = 0..10!!
                    elif (a % 2) == 0:  # (0,2), (4,6)
                        sw = int(((k3 >> 1) & 1) ^ int(k3 & 1))  # f1 ^ f0!
                    else:               # (1,3), (5,7)
                        sw = int((k3 >> 1) & 1)                  # f1!
                else:          # d=4: (0,4), (1,5), (2,6), (3,7) -> wires 0..7 are ALL ZERO when k>=8!!
                    # So don't-care when k >= 8!! Use exact `((k3 >> 2) & 1) ^ int((a % 4) < (k3 % 4))`!!
                    sw = int(((k3 >> 2) & 1) ^ int((a % 4) < (k3 % 4)))
            tt |= sw << k
        ctrls.append(tt)

    # VERIFY ON ALL k = 0..10!!
    for k in range(11):
        st = list(range(11 - k)) + [None] * k
        for (a, b), tt in zip(swaps, ctrls):
            if (tt >> k) & 1:
                st[a], st[b] = st[b], st[a]
        exp = [None] * k + list(range(11 - k))
        assert st == exp, f"FAIL at k={k}: got {st}, exp {exp}"
    print("ALL k = 0..10 VERIFIED PERFECTLY!!")

    # NOW COUNT HOW MANY NONLINEAR FUNCTIONS OF F = (f0, f1, f2, f3) ARE NEEDED FOR ALL 17 SWAPS!!
    tt_f = [sum(((k >> i) & 1) << k for k in range(11)) for i in range(4)]
    tt_1 = (1 << 11) - 1
    def rank_mod(vecs, base):
        b = []
        for v in base:
            x = v
            for p in b: x = min(x, x ^ p)
            if x: b.append(x); b.sort(reverse=True)
        r0 = len(b)
        for v in vecs:
            x = v
            for p in b: x = min(x, x ^ p)
            if x: b.append(x); b.sort(reverse=True)
        return len(b) - r0

    nonlin_dim = rank_mod(ctrls, [tt_1] + tt_f)
    print(f"NONLINEAR DIMENSION OVER F = (f0, f1, f2, f3): ONLY **{nonlin_dim}** (DOWN FROM **4** IN #44!!)!!")
    for (a, b), tt in zip(swaps, ctrls):
        # Express in terms of f0, f1, f2, f3, f0*f1!
        print(f"  ({a:2d},{b:2d}): tt={tt:011b}")

test_d8_first()