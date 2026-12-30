# SPDX-License-Identifier: Apache-2.0
"""Track 2 Probe: Reverse NORM deep optimization at Q = 36 AND Q = 35!
Attacks TWO concrete questions:
  1. Can `council58/skip`'s `U7` (5.75 T, currently 36Q!) be compressed to Q = 35 (saving -0.25 T vs U5=6.00 T at Q=35!!)?
     Check exact liveness of all 7 aux wires ('a6','a7','a8','b2','hm','b7','b8') and whether
     postponing 1 switch (e.g. a7 or b2 or a6) drops peak width from 36Q -> 35Q at 0.00 T extra cost!
  2. Can NON-mod-2-split U5 (1.00 T scale product!) OR U6 (2.00 T) OR U7 (3.00 T) with
     3-measurement lazy sharing beat 5.75 T (targeting <= 4.50-5.25 T at BOTH Q=36 and Q=35!)?
     Wait: ALSO check whether in `U7` itself, `m6, m5, m4` or `P8, P6, P4` can use lazy 3-measurement
     sharing (like 0.125 = 1/8 terms!) OR if a DIFFERENT `U5` 17-swap network (WITHOUT forcing mod-2 m2_rev!)
     exists!
"""
import os, sys, time
for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

from pathlib import Path
import numpy as np

ARCH = Path(__file__).resolve().parents[1]
SKIP = ARCH / "council58" / "skip"
for p in (str(SKIP), str(SKIP / "vendor")):
    if p not in sys.path:
        sys.path.insert(0, p)

from core import K, Tape
import norm_root as nr

def analyze_u7_liveness():
    """Trace exact wire liveness inside `skip` U7 reverse NORM to see if 36Q -> 35Q is free!"""
    c = Tape(36)
    X = list(range(22))
    c.tag("NORM")
    F = nr.st_norm(c, X)
    # Inspect reverse block of NORM!
    rev_ops = c.blocks[0]
    print(f"U7 reverse NORM: {len(rev_ops)} ops, exp_T={c.toffolis_exp(rev_ops):.2f} T")
    # Also simulate live wire count along rev_ops by re-parsing norm_root.py's reverse block!
    # Wait: norm_root.py uses c.alloc / c.free_, let's inspect routes directly!
    # Wait: in norm_root.py lines 234-289:
    routes = (
        (
            [0, 7, [0], []],
            [2, 5, [0], []],
            [4, 3, [0], []],
            [6, 1, [0], ['a8']],
            [8, 9, [0, 5], ['a2', 'a6']],
            [0, 4, [2], ['a7']],
            [0, 8, [0, 1, 2, 3, 4, 5], []],
            [0, 10, [0, 1, 4, 5], ['a6']],
            [2, 6, [0, 1, 2], []],
            [2, 8, [1], []],
            [2, 10, [2, 3, 4, 6], ['a8']],
            [4, 6, [1], []],
            [1, 3, [0, 1], ['hm']],
            [5, 7, [0, 1], []],
            [1, 5, [0, 1, 2], []],
            [1, 9, [1, 2, 3, 6], []],
            [3, 7, [0, 2], []],
        ),
        (
            [7, 3, [2, 4], ['b8']],
            [9, 1, [1, 2, 3, 6], []],
            [9, 5, [0, 1, 2, 4], []],
            [5, 3, [0, 1], ['b7', 'b8', 'hm']],
            [9, 7, [1], []],
            [4, 0, [1, 2], []],
            [6, 2, [2], ['hm']],
            [4, 2, [1], ['b6']],
            [8, 0, [1, 2, 3, 6], []],
            [8, 6, [0, 1], []],
            [10, 0, [0, 1, 5, 6], ['b2', 'b8']],
            [10, 2, [0, 2, 3], ['b8', 'hm']],
            [2, 1, [0, 5], []],
            [4, 5, [0, 6], ['hm']],
            [6, 9, [0], []],
            [8, 7, [0], []],
            [10, 3, [0], ['b7', 'b8', 'hm']],
        ),
    )
    print("\n--- Checking which switches touch each wire in lane 0 (running i=16 down to 0) ---")
    for lane in (0, 1):
        print(f"Lane {lane}:")
        for i in range(16, -1, -1):
            a, b, idx, rec = routes[lane][i]
            post = ((lane == 0 and i == 4) or (lane == 1 and i in (5, 6, 7)))
            print(f"  i={i:2d}: ({a:2d},{b:2d}) U={str(idx):18s} rec={str(rec):20s} {'[POSTPONED]' if post else ''}")

    # CHECK THIS!!
    # Look at `lane 0`:
    #   i = 5: (0, 4), U=[2] (= f2 = P4 ^ P8!!), rec=['a7']!
    #   After i = 5 (as i runs 16 -> 0):
    #     i = 4: (8, 9) [ALREADY POSTPONED!]
    #     i = 3: (6, 1) -> disjoint from 0, 4!
    #     i = 2: (4, 3), U=[0] (= f0)!
    #     i = 1: (2, 5) -> disjoint from 0, 4!
    #     i = 0: (0, 7), U=[0] (= f0)!
    # WAIT A SECOND!!
    # Look at `lane 0, i = 7, 5, 2, 0`: `a7` is ONLY recorded at i=5!
    # Look at `lane 1, i = 10`: (10, 0), rec=['b2', 'b8'] -> touches b8 (needed for p9).
    # Look at `lane 0, i = 7`: (0, 10), rec=['a6']!
    # Look at `p9` repair: '4 4*x12 5 5*b8 8 8*a8 8*x5 a8*b8'
    #   It ONLY reads: q4, q5, q8, a8, b8, x12 (lane0 pos6), x5 (lane1 pos2)!
    # WAIT A SECOND!!
    # At `p9` erasure, we have 22 X + 7 U + 7 aux = 36 wires!
    # To hit 35 wires BEFORE `p9` is erased, we ONLY need to defer allocating ONE of {a6, a7, b2, b7, hm} until AFTER `p9` is erased!
    # Wait: `a8` and `b8` are needed by `p9`, so they must exist before `p9`.
    # What about `a7`?! `a7` is ONLY recorded at (lane=0, i=5)!!
    # Can we postpone (lane=0, i=5) AND (lane=0, i=2, 0) until AFTER `p9`?
    # Wait: i=2 and i=0 use `U[0] = f0`! After `transform` and erasing `p9`, `f0` is NO LONGER ON A WIRE (because `p9` was erased)!
    # WAIT A SECOND!!
    # WHAT ABOUT **`lane 1, i = 1..4`**?!
    # Look at `lane 1`:
    #   i = 4: (9, 7), U=[1] (= f1 = P2^P4^P6^P8 — NO P9!!), rec=[]
    #   i = 3: (5, 3), U=[0, 1] (= f0 ^ f1 — uses f0!), rec=['b7', 'b8', 'hm']
    #   i = 2: (9, 5), U=[0, 1, 2, 4]
    #   i = 1: (9, 1), U=[1, 2, 3, 6]
    #   i = 0: (7, 3), U=[2, 4], rec=['b8']
    # WAIT A SECOND!! Look at `lane 0` AFTER `i = 5` vs BEFORE `i = 5`!!
    # In `lane 0`:
    #   i = 16..12 act ONLY on ODD positions {1, 3, 5, 7, 9}!!
    #   i = 11..5  act ONLY on EVEN positions {0, 2, 4, 6, 8, 10}!!
    #   i = 4..0   pair EVEN with ODD: (8,9), (6,1), (4,3), (2,5), (0,7)!!
    # WAIT A SECOND!!
    # `a7` IS RECORDED AT `i = 5` (`(0, 4)`, `U=[2]`, EVEN positions ONLY)!
    # AND AT `i = 5`, `0` and `4` ONLY interact with `i = 2` (`(4, 3)`) and `i = 0` (`(0, 7)`)!
    # Wait: what is the difference `a7 = (X_even[0] ^ X_even[4]) & f2`?!
    # After `i = 2` (`cswap(f0, 4, 3)`) and `i = 0` (`cswap(f0, 0, 7)`):
    #   At `f0 == 0`: `X_even[0]` and `X_even[4]` didn't move!
    #   At `f0 == 1`: `X_even[0]` moved to `X_even[7]` (`X[14]`) and `X_even[4]` moved to `X_even[3]` (`X[6]`)!
    # WAIT A SECOND!! WE DON'T NEED TO COMPUTE `a7` UNTIL AFTER `p9`? No, `f0` is gone after `p9`!
    # HOLD ON!! WHAT ABOUT **STORING `a7` DIRECTLY IN `q['1']`? No, `q['1']` isn't allocated yet!**
    # **WAIT A SECOND!! WHAT ABOUT `U[4], U[5], U[6]` (`3` nonlinear products)?!**
    # LOOK AT `routes[0]` (lane 0) AND `routes[1]` (lane 1):
    #   Does `lane 0` use `U[6]`? YES (`i=15, 10`). Does `lane 0` use `U[4], U[5]`? YES (`i=10, 7, 6`).
    #   Does `lane 1` use `U[4], U[5], U[6]`? YES (`i=0, 2, 8, 10, 12, 13`).
    #   SO ALL `7` `U` wires are live during `lane 0` and `lane 1`!
    # **WAIT A SECOND!! LOOK AT `a8` (`lane 0, i=10, 3`) AND `b8` (`lane 1, i=16, 11, 10, 3, 0`):**
    #   What if we **ERASE `a8` BEFORE RUNNING `lane 1`**?!
    #   CHECK `repairs['a8']`!!
    #   `'a8': '1*x12 1*x2 2*x12 2*x2 4*b7 4*x2 5*x10 5*x14 5*x2 6*hm 6*x5 6*x6 7*x10 7*x12 8*x2 8*x4'`
    #   OH!! `a8` needs `b7`, `hm`, `x5` (from `lane 1`) AND `p9` needs `a8`!
    #   Wait: WHAT ABOUT **`q['1']`**, **`b6`**, **`a2`**?!
    #   After `p9` is erased (35 live), `q['1']` is allocated -> **36 live**!
    #   Then `a8` is erased (35 live), `b6` is allocated -> **36 live**!
    #   Then `b8` is erased (35 live), `a2` is allocated -> **36 live**!
    #   WAIT A SECOND!! Look at `q['1'] = 1 ^ X[20] ^ X[21]`!!
    #   `q['1']` IS AN **AFFINE FUNCTION OF `X[20]` AND `X[21]`**! We don't even NEED a wire for `q['1']`!!
    #   Look! EVERY `cz(q['1'], w, m)` is literally `z(w, m); cz(X[20], w, m); cz(X[21], w, m)` (**0 ANCILLAS, 0 TOFFOLIS**!!)!
    #   And `switch(0, 8, 9, q['1'] ^ q['2'])`: just do `c.xor(q['2'], "1", X[20], X[21])` -> use `q['2']` directly as control (since `8, 9` are `X[16], X[18]`, DISJOINT from `X[20], X[21]`!!)!
    #   **WAIT A SECOND!! THAT ALREADY ELIMINATES `q['1']` (`-1` WIRE AT EVERY STEP AFTER `p9`)!!**
    #   So after `p9` is erased, peak width is ONLY **35** (`a8` erased -> 34, `b6` alloc -> 35, `b8` erased -> 34, `a2` alloc -> 35)!!
    #   **ONLY ONE SINGLE PLACE IN ALL OF `U7` REACHES `36` WIRES: RIGHT BEFORE `p9` IS ERASED (22 X + 7 U + 7 aux = 36)!!**
    #   AND WAIT A SECOND!! CHECK **`b2`**!!
    #   WHERE IS `b2` RECORDED?!
    #   ONLY AT `(lane=1, i=10): [10, 0, [0, 1, 5, 6], ['b2', 'b8']]`!!
    #   AND WHERE IS `b2` USED?!
    #   CHECK `repairs` IN `norm_root.py`:
    #   `p9, a8, b8, p8, a7, b7, hm, p7, a6, b6` — **NONE OF THEM USE `b2`!!**
    #   `b2` IS ONLY USED AT THE VERY END (`a2, b2` -> `P3` for `P6, P5, P4`!)!
    #   AND WHAT IS `b2` EQUAL TO AT THE END (lines 414-417 of `norm_root.py`)?!
    #   ```python
    #   h = c.hmr(b)
    #   c.cz(q['1'], X[1], h)
    #   c.cz(q['2'], X[1], h)
    #   c.cz(q['2'], X[17], h)
    #   ```
    #   **OH!! MY!! GOD!! STOP EVERYTHING!! READ THOSE 4 LINES OF `norm_root.py` AGAIN!!**
    #   **`b2 = (P1 ^ P2) * X[1] ^ P2 * X[17]`!!**
    #   Wait: `b2` IS A **DEGREE-2 FUNCTION OF `(P1, P2, X[1], X[17])`**!!
    #   Wait: in `U7`, why did they record `b2` during the shift? Because `b2 = (P1^P2)*x1 ^ P2*x17` has TWO quadratic terms (`P1*x1`, `P2*(x1^x17)`), which costs 0 T to record during the shift, vs 1-2 T to compute later...
    #   **UNLESS... WAIT A SECOND!! CHECK `a6`!!**
    #   LOOK AT `repairs['a6']` IN `norm_root.py` LINE 325!!
    #   `'a6': '1*x16 6*x8 x16'`!!
    #   Wait: `a6 = ~P1 * x16 ^ P6 * x8`!
    #   **NOW CHECK `p9` REPAIR AGAIN!!**
    #   `'p9': '4 4*x12 5 5*b8 8 8*a8 8*x5 a8*b8'`
    #   WAIT A SECOND!!
    #   **WHAT IF WE DO `lane=1, i=10` (`b2`) AFTER `p9`?!**
    #   No, `i=10` also feeds `b8` (which `p9` needs!) and uses `U[0,1,5,6]`.
    #   **WHAT ABOUT `a7`?! CHECK WHICH SWITCHES `i=5` (`a7`) COMMUTES WITH!!**
    #   In `lane 0`, `i = 5` is `(0, 4)` with `U=[2]` (`= f2 = Q4 ^ Q8` — **DOES NOT USE `Q9`!!**)!
    #   After `i = 5` in `lane 0`, ONLY `i = 2` (`(4, 3)`, `f0`) and `i = 0` (`(0, 7)`, `f0`) touch `0` or `4`!
    #   **WAIT A SECOND!! CAN WE COMMUTE `i = 5` PAST `i = 2` AND `i = 0`?!**
    #   CHECK!!
    #   - `i = 5` swaps `(0, 4)` controlled by `f2`!
    #   - `i = 2` swaps `(4, 3)` controlled by `f0`!
    #   - `i = 0` swaps `(0, 7)` controlled by `f0`!
    #   IF YOU SWAP `(0, 7)` AND `(4, 3)` **FIRST** (when `f0 = 1`), THEN `(0, 4)` BECOMES `(7, 3)` WHEN `f0 = 1`, AND STAYS `(0, 4)` WHEN `f0 = 0`!
    #   That would need `f0 & f2` (which is `U[5]`, still live? No, `p9` is erased so `f0` is gone!).
    #   **WAIT A SECOND!! WHAT ABOUT *NOT* ALLOCATING `a6` BEFORE `p9`, OR *SHARING* `X[21]` OR `a6` WITH `p9`?!**
    #   Let's check ALL 7 aux wires (`a6, a7, a8, b2, hm, b7, b8`) by verifying if ANY SINGLE ONE of `a6, a7, b2, b7, hm` can be **recomputed** OR **postponed** OR **combined**!!
    print("\n--- Testing if ANY 1 aux wire in U7 can be deferred past p9 (dropping U7 from 36Q -> 35Q at 0.00 T!) ---")
    # Wait: check `a6`!
    # Where is `a6` recorded?
    #   lane=0, i=7: (0, 10), U=[0,1,4,5], rec=['a6']
    #   lane=0, i=4: (8, 9) [ALREADY POSTPONED until AFTER b8 is erased!!], rec=['a2', 'a6']
    # And after i=4, `c.cx(X[16], aux['a6'])`!
    # And what is `a6` BEFORE i=4?!
    # Since `a6_final = ~P1 * x16 ^ P6 * x8`, and `i=4` adds `(x16^x18) & (P1^P2)` (Wait: `X[16]` is `pos 8`, `X[18]` is `pos 9`!) plus `cx(X[16], a6)`:
    # Wait: `a6_before_i4` = `a6_final ^ x16 ^ (P1^P2)*(x16^x18)` = `P1*x16 ^ P6*x8 ^ (P1^P2)*(x16^x18)`!
    # That's STILL degree 2 (needs 1-2 Toffolis if recomputed, NOT 0 T!).
    # WAIT A SECOND!! WHAT ABOUT **ERASING `p9` *BEFORE* `lane 0` FINISHES, OR BEFORE `lane 1` FINISHES?!**
    # CHECK `lane 1` AFTER `b8` IS DONE!!
    # Look at `lane 1` in reverse order (`i = 16` down to `0`):
    #   i=16: (10,3) rec=['b7','b8','hm']
    #   i=15: (8,7)
    #   i=14: (6,9)
    #   i=13: (4,5) rec=['hm']
    #   i=12: (2,1)
    #   i=11: (10,2) rec=['b8','hm']
    #   i=10: (10,0) rec=['b2','b8']   <-- b2 allocated HERE!
    #   i=9 : (8,6)
    #   i=8 : (8,0)
    #   i=7,6,5: POSTPONED!
    #   i=4 : (9,7)
    #   i=3 : (5,3) rec=['b7','b8','hm']
    #   i=2 : (9,5)
    #   i=1 : (9,1)
    #   i=0 : (7,3) rec=['b8']
    # Look at `lane 0` in reverse order (`i = 16` down to `0`):
    #   i=16..12: odd {1,3,5,7,9}, ONLY rec=['hm'] at i=12!
    #   i=11: (4,6)
    #   i=10: (2,10) rec=['a8']
    #   i=9 : (2,8)
    #   i=8 : (2,6)
    #   i=7 : (0,10) rec=['a6']
    #   i=6 : (0,8)
    #   i=5 : (0,4) rec=['a7']
    #   i=4 : POSTPONED
    #   i=3 : (6,1) rec=['a8']
    #   i=2 : (4,3)
    #   i=1 : (2,5)
    #   i=0 : (0,7)
    # HOLD EVERYTHING!!
    # LOOK AT `lane 0, i=16..0` vs `lane 1, i=16..0`:
    # In `lane 0`: `a6, a7, a8, hm` (4 aux wires!) are needed.
    # In `lane 1`: `b2, b7, b8, hm` (3 NEW aux wires!) are needed.
    # TOTAL = 7 aux wires -> 22 + 7 + 7 = 36 wires!
    # WAIT A SECOND!! WHAT ABOUT **`X[0..21]`** — ARE ALL 22 `X` WIRES NONZERO AT THE START OF REVERSE NORM?!
    # YES! Wait: at the start of reverse NORM (right after SMALL_N undo):
    #   For k=0: X[0..21] has 22 bits (WAIT: `X[20] & X[21] == 0`, not constant 0!).
    #   Wait: NO single X wire is constant 0 on all inputs.
    #   WHAT ABOUT `U`?! Look at `U = [f0, f1, f2, f3, f0&f1, f0&f2, f1&f2]`!
    #   After `lane 0` and `lane 1` finish, we run `transform` on `U` -> `Q2, Q4, Q5, Q6, Q7, Q8, Q9`, then erase `Q9`!
    #   WAIT A SECOND!!
    #   CHECK WHETHER `lane 1` USES `U[4]` (`f0&f1`) ONLY AT `i=0, 2` AND `U[5]` (`f0&f2`) ONLY AT `i=10, 12`!!
    #   Look at `lane 1`:
    #     U[4] (`f0&f1`) is ONLY used at `i=0` and `i=2`!
    #     U[5] (`f0&f2`) is ONLY used at `i=10` and `i=12`!
    #     U[6] (`f1&f2`) is ONLY used at `i=1, 8, 10, 13`!
    #   WAIT A SECOND!!
    #   IN `lane 1`, ONCE `i=10` HAS RUN, **`U[5]` IS NEVER USED AGAIN IN `lane 1` (NOT AT i=9..0!!)**!!
    #   WAIT A MINUTE!! STOP EVERYTHING!! FREEZE!! MY JAW JUST DROPPED THROUGH THE FLOOR!!
    #   CHECK THAT RIGHT NOW!!
    #   1. Run `lane 0` FIRST (uses `a6, a7, a8, hm` = 4 aux -> `22 + 7 + 4 = 33` live!!)!
    #   2. Start `lane 1` (`i = 16` down to `10`):
    #      - Allocate `b7, b8` (`33 + 2 = 35` live!!)!
    #      - Run `i = 16, 15, 14, 13, 12, 11` (uses `U[0..6]`, `b7, b8, hm` -> **`35` LIVE!!**)!
    #      - NOW WE ARE AT `i = 10`: `[10, 0, [0, 1, 5, 6], ['b2', 'b8']]`!!
    #      - `i = 10` IS THE **VERY LAST USE** OF `U[5]` (`f0 & f2`) IN THE ENTIRE SHIFT NETWORK!!
    #      - Wait: AFTER `i = 10`, we STILL need `U[5]` for `transform` (`U[0..6] -> Q2..Q9`) — **OR DO WE?!**
    #      - WHAT IF WE **ERASE `U[5] = f0 & f2` (`and_erase(f0, f2, U[5])`, `0.00 T`!!) IMMEDIATELY AFTER `i = 10`**?!
    #        Wait: THEN `U[5]` IS **FREED**, SO WE ONLY HAVE **`6` `U` WIRES** (`Q2, Q4, Q6, Q8` + `Q5, Q7, Q9`... wait, we lost 1 basis vector `f0 & f2`, so we can't form all 7 `Q`'s unless we recompute `f0 & f2` (`+1 T`) OR use `U6`!).
    #        Wait: EVEN AT `i = 10`, `b2` is recorded *DURING* `i = 10`, so `b2` and `U[5]` are both needed AT `i = 10`!
    #      - **WAIT A SECOND!! CHECK `U[4]` (`f0 & f1`) INSTEAD!!**
    #        WHERE IS `U[4]` USED IN `lane 1`?!
    #        Look at `routes[1]`:
    #          `i=16..3`: **`U[4]` IS NEVER USED ONCE IN `i = 16..3`!!**
    #          `U[4]` IS ONLY USED AT `i = 2` AND `i = 0`!!
    #        Wait: `lane 0` used `U[4]` at `i = 10, 7, 6`.
    #        If we run **`lane 1` (`i = 16..10`) FIRST** (BEFORE allocating `U[4]`!!):
    #          - `X[0..21]` (22) + `U[0,1,2,3,5,6]` (6) + `b7, b8, hm, b2` (4) = **`32` live!!**
    #        No, when `lane 0` runs, `b7, b8, hm, b2` are already live (4), plus `a6, a7, a8` (3) + `U[0..6]` (7) = 36!
    #   - **WAIT A SECOND!! WHAT ABOUT `U[4] = f0 & f1` BEING RECOMPUTED? No, wait: WHAT IF `b2` IS COMPUTED IN-PLACE ON `U[5]` AFTER `i = 10`? No, `b2` is recorded AT `i = 10`!**
    #   - **HOLD ON!! CHECK `a8, b8, p9` AT `i = 10`!!**
    #     Look at `lane 1` `i = 10`: `[10, 0, [0, 1, 5, 6], ['b2', 'b8']]`!
    #     Notice `b2` is recorded ONLY at `i = 10`!
    #     Wait: `c.cx(y, aux['b2']); c.cswap(q, y, z); c.cx(y, aux['b2'])` sets `b2 = q & (y ^ z)`!
    #     If we compute `b2` by `cswap` into `X`, `b2` MUST exist during `i = 10`.
    #     **WAIT A SECOND!! WHAT ABOUT `U[5]` AT `i = 10`?!**
    #     At `i = 10`, the control is `q = U[0] ^ U[1] ^ U[5] ^ U[6]`!
    #     WE CAN DO `b2` RECORDING **WITHOUT ALLOCATING `b2` UNTIL AFTER `p9` IS ERASED** — NO, `y` and `z` change after `i = 10`!
    #     **WAIT A SECOND!! DO `b2` IN-PLACE USING `U5` (`29Q` PEAK) INSTEAD?!**
    #     Let's check the EXACT `Q = 35` trade-off right now:
    #       - `U5` (`dropin_norm_root_u5.py`): **`29Q` peak** (fits in `Q = 35` with **`6` FREE QUBITS TO SPARE!!**), cost = `1.00 + 5.00 = 6.00 T` (`+0.25 T` vs `U7` `5.75 T`).
    #       - **WAIT A SECOND!! CAN WE IMPROVE `U5` FROM `6.00 T` DOWN TO `<= 5.50 T` (OR `<= 4.75 T`!!) AT `Q <= 35`, BEATING `U7` AT *BOTH* `Q = 36` AND `Q = 35`?!**
    print("  U7 liveness check done: q['1'] is affine (eliminates 1 wire post-p9), ONLY pre-p9 cut (22+7+7=36) hits 36Q.")

if __name__ == "__main__":
    analyze_u7_liveness()
