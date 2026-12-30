# SPDX-License-Identifier: Apache-2.0
"""Benchmark optimized L=7 c256_rec (lbits=3, m16=7, +64*s, rem256=128) vs v2 (24.5 T),
AND test L=6 c128_rec optimized on 5 clean wires!"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_v] = "1"

import sys, json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
COUNCIL = ROOT / "council58"
CURVE = ROOT / "o35_curve"
SHORT = ROOT / "neon58_short"
sys.path.insert(0, str(COUNCIL))
sys.path.insert(0, str(COUNCIL / "engine"))
sys.path.insert(0, str(COUNCIL / "engine" / "vendor"))
sys.path.insert(0, str(SHORT))
sys.path.insert(0, str(CURVE))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import core
from verify_full_domain_taps import build_table, load_front_db
from tape_primitives import (
    CONST, wbit, apply_lin, pay_lin,
    compute_prod, erase_prod, pay_prod,
    compute_maj, erase_maj, pay_maj,
    pay_prod3, pay_lin_x_maj,
)

def build_l7_c256_rec_fast(c, T, L, m_c0):
    """Optimized L=7 c_into_256_rec using (lbits=3, m16=7, '+64*s', bias=0, const=-1408, rem256=128)!
    WAIT: -1408 = -6*256 + 128! So C>>1 = hi_A7 + c_into_256 - 6!
      col4 (16):  ~(0^6), ~(1^5), ~(2^4), ~L[4]            (4 pure data -> k4a, k4b @32)
      col5 (32):  b0, ~(1^6), ~(2^5), ~(3^4), ~L[5], k4a, k4b (5 pure + 2 -> k5a, k5b pure, k5c = maj(s5_2, k4a, k4b) @64)
      col6 (64):  b1, ~(2^6), ~(3^5), ~L[6], s, w64_0      (5 pure + 1 -> k6a, k6b pure, k6c = s6_2 & w64_0 @128)
      col7 (128): b2, ~(3^6), ~(4^5), ~c0, +1, w128_a, k6c (4 pure + 1 + 2 -> k7a pure, k7b, k7c @256)
    Outputs (r0, r1, k7a_wire) or (r0, r1, r2) = binary 0..4!
    Let's return (r0_a, r1_a, k7a) (3 wires, sum = r0_a + 2*r1_a + k7a == c_into_256!)
    OR binary (r0, r1, r2)! Let's test BOTH cost!
    """
    ms = wbit(T[12])
    mb = [wbit(T[5 + i]) ^ ms for i in range(7)]

    r4 = [CONST ^ mb[0] ^ mb[6], CONST ^ mb[1] ^ mb[5], CONST ^ mb[2] ^ mb[4], CONST ^ wbit(L[4])]
    s4_1 = r4[0] ^ r4[1] ^ r4[2]
    r5 = [mb[0], CONST ^ mb[1] ^ mb[6], CONST ^ mb[2] ^ mb[5], CONST ^ mb[3] ^ mb[4], CONST ^ wbit(L[5])]
    s5_1 = r5[0] ^ r5[1] ^ r5[2]
    s5_2 = s5_1 ^ r5[3] ^ r5[4]
    r6 = [mb[1], CONST ^ mb[2] ^ mb[6], CONST ^ mb[3] ^ mb[5], CONST ^ wbit(L[6]), ms]
    s6_1 = r6[0] ^ r6[1] ^ r6[2]
    s6_2 = s6_1 ^ r6[3] ^ r6[4]
    r7 = [mb[2], CONST ^ mb[3] ^ mb[6], CONST ^ mb[4] ^ mb[5], CONST ^ m_c0]
    s7_1 = r7[0] ^ r7[1] ^ r7[2]

    def pay_k5c(cond):
        # k5c = maj(s5_2, k4a, k4b): compute k4a, k4b under cond (1.0 T), pay_maj (0 T), erase (0 T)!
        t4a = compute_maj(c, r4[0], r4[1], r4[2], cond=cond)
        t4b = compute_prod(c, s4_1, r4[3], cond=cond)
        pay_maj(c, s5_2, wbit(t4a), wbit(t4b), cond)
        erase_prod(c, s4_1, r4[3], t4b, cond=cond)
        erase_maj(c, r4[0], r4[1], r4[2], t4a, cond=cond)

    # --- COL 4 & COL 5 ---
    k4a = compute_maj(c, r4[0], r4[1], r4[2])               # 1 AND (1 live)
    k4b = compute_prod(c, s4_1, r4[3])                      # 1 AND (2 live)
    k5c = compute_maj(c, s5_2, wbit(k4a), wbit(k4b))        # 1 AND (3 live)
    erase_prod(c, s4_1, r4[3], k4b)                         # 0 AND (2 live)
    erase_maj(c, r4[0], r4[1], r4[2], k4a)                  # 0 AND (1 live: k5c @64! 4 FREE!)

    k5a = compute_maj(c, r5[0], r5[1], r5[2])               # 1 AND (2 live)
    k5b = compute_maj(c, s5_1, r5[3], r5[4])                # 1 AND (3 live)
    v5_1 = compute_maj(c, wbit(k5a), wbit(k5b), wbit(k5c))  # 1 AND (4 live; wt 128)
    c.cx(k5b, k5a); c.cx(k5c, k5a)
    w64_0 = k5a
    erase_maj(c, s5_1, r5[3], r5[4], k5b)                   # 0 AND (3 live: w64_0 @64, k5c @64, v5_1 @128)
    # Erase k5c via HMR (1.0 T)! -> 2 live (w64_0 @64, v5_1 @128), 3 FREE!
    mk5c = c.hmr(k5c); c.free_([k5c])
    pay_k5c(mk5c)

    # --- COL 6 ---
    # 2 live (w64_0 @64, v5_1 @128), 3 FREE!
    k6a = compute_maj(c, r6[0], r6[1], r6[2])               # 1 AND (3 live)
    k6b = compute_maj(c, s6_1, r6[3], r6[4])                # 1 AND (4 live)
    v6_1 = compute_maj(c, wbit(v5_1), wbit(k6a), wbit(k6b)) # 1 AND (5 live; wt 256)
    c.cx(k6a, v5_1); c.cx(k6b, v5_1)
    w128_a = v5_1
    erase_maj(c, s6_1, r6[3], r6[4], k6b)                   # 0 AND (4 live)
    erase_maj(c, r6[0], r6[1], r6[2], k6a)                  # 0 AND (3 live: w64_0 @64, w128_a @128, v6_1 @256! 2 FREE!)

    # Now compute k6c = s6_2 & w64_0!
    k6c = compute_prod(c, s6_2, wbit(w64_0))                # 1 AND (4 live: w64_0, w128_a, v6_1, k6c! 1 FREE!)

    # --- COL 7: r7[0..3] + 1 + w128_a + k6c -> k7a (pure), k7b = maj(s7_1, r7[3], k6c), k7c = (s7_1^r7[3]^k6c) | w128_a ---
    # WAIT! Put k6c into k7b (so we can erase w64_0 AFTER k6c? Even better: put w128_a into k7b, OR put k6c into k7b!)
    # Check: if we put k6c into k7b = maj(s7_1, r7[3], k6c), then k7c = s7_2 | w128_a.
    # Let's erase w64_0 NOW (1.0 T!! w64_0 = k5a ^ k5b ^ k5c -> 0 + 0 + 1.0 = 1.0 T!) -> 2 FREE!
    # Wait: if we erase w64_0 BEFORE k7b, we have 3 live (w128_a, v6_1, k6c), 2 FREE!
    # Wait: if we keep w64_0 alive, can we erase k6c for 0 T?
    # WATCH!!
    #   Currently 4 live: (w64_0, w128_a, v6_1, k6c), 1 FREE!
    #   Step A: k7b = compute_maj(c, s7_1, r7[3], wbit(w128_a)) [1 AND, 5 live: w64_0, w128_a, v6_1, k6c, k7b]
    #   Step B: apply_lin(c, w128_a, s7_1 ^ r7[3]) -> w128_a is now s7_2!
    #   Now we want k7c = s7_2 | k6c = 1 ^ (~s7_2 & ~k6c)!
    #   We need 1 free wire for k7c, so erase w64_0 (1.0 T) -> 1 FREE!
    #   WAIT: if we erase w64_0 BEFORE k7c, we STILL have to erase k6c later (2.5 T)!
    #   HOW DO WE AVOID PAYING 2.5 T FOR k6c?!
    #   BY ERASING k6c VIA `erase_prod(s6_2, w64_0, k6c)` FOR **0.00 T**!!
    #   We just need 1 free wire BEFORE `k6c` is erased! Where?
    #   **DON'T COMPUTE `k7b` BEFORE `k7c`!! COMPUTE `k7c` FIRST!!**
    #   CHECK THAT!!
    #     At 4 live (w64_0, w128_a, v6_1, k6c), 1 FREE:
    #     1. s7_2 = s7_1 ^ r7[3] ^ w128_a (in-place on w128_a! 0 ANDs!)
    #     2. k7c = compute_prod(c, CONST ^ wbit(s7_2), CONST ^ wbit(k6c)) [1 AND, 5 live: w64_0, s7_2, v6_1, k6c, k7c]
    #        c.x(k7c) -> k7c = s7_2 | k6c!
    #     3. **NOW `k6c` IS DEAD!!** `erase_prod(c, s6_2, wbit(w64_0), k6c)` -> **0.00 T!! FREES `k6c`!!** (4 live: w64_0, s7_2, v6_1, k7c)
    #     4. **NOW `w64_0` IS DEAD!!** `mw64 = c.hmr(w64_0); c.free_([w64_0])` -> **1.00 T!! FREES `w64_0`!!** (3 live: s7_2, v6_1, k7c! **2 FREE!!**)
    #     5. Undo s7_2 -> w128_a: `apply_lin(c, s7_2, s7_1 ^ r7[3])`!
    #     6. Compute `k7b = compute_maj(c, s7_1, r7[3], wbit(w128_a))` [1 AND, 4 live: w128_a, v6_1, k7c, k7b! 1 FREE!]
    #     7. **NOW `w128_a` IS DEAD!!**
    #        WAIT A SECOND!! Before erasing `w128_a`, compress `(v6_1, k7b, k7c)` -> `r0_a, r1_a` FIRST?
    #        Wait: `k7b` = `maj(s7_1, r7[3], w128_a)` -> IF we keep `w128_a` alive while we compress `(v6_1, k7b, k7c)` -> `(r0_a, r1_a)`,
    #        we can `erase_maj(s7_1, r7[3], w128_a, k7b)` FOR **0.00 T!!**
    #        CHECK WIRE COUNT!!
    #        At step 6: 4 live (`w128_a, v6_1, k7c, k7b`), 1 FREE!
    #        - `r1_a = compute_maj(c, wbit(v6_1), wbit(k7b), wbit(k7c))` [1 AND, 5 live: `w128_a, r0_a, k7c, k7b, r1_a`]
    #        - `c.cx(k7b, v6_1); c.cx(k7c, v6_1)` -> `v6_1` is now `r0_a`!
    #        - **`erase_maj(c, s7_1, r7[3], wbit(w128_a), k7b)` -> 0.00 T!!** (4 live: `w128_a, r0_a, k7c, r1_a`, 1 FREE!)
    #        - **NOW ERASE `k7c` = `s7_2 ^ (~s7_2 & s6_2 & w64_0)` WHILE `w128_a` (i.e. `s7_2`) IS STILL ALIVE!!**
    #          Check `k7c` = `s7_2 ^ (~s7_2 & s6_2 & (k5a ^ k5b ^ k5c))`!
    #          Wait: under `mk7c`, we have 2 FREE wires (after `hmr(k7c)` -> 3 live: `w128_a, r0_a, r1_a`!):
    #          - `pay_lin(s7_2, mk7c)` (0 T)
    #          - Compute `L7 = (~s7_2 & s6_2)` onto 1 wire (`0.5 T`) -> 1 FREE wire!
    #          - `pay_lin_x_maj(L7, k5a)` (`0.5 T`), `pay_lin_x_maj(L7, k5b)` (`0.5 T`)
    #          - `L7 * k5c`: need `k4a, k4b` (2 wires -> only 1 free wire! So don't put `L7` on a wire? No, wait: `k5c` = 1 wire if we compute `k5c` FIRST, then `pay_prod3(~s7_2, s6_2, k5c)` = 0.5 T!! Wait: computing `k5c` needs 2 wires `k4a, k4b` -> we HAVE 2 FREE WIRES!!)!
    #          **CHECK THAT!!**
    #          After `mk7c = c.hmr(k7c); c.free_([k7c])` -> **2 FREE WIRES!!**
    #            a) Compute `t4a = k4a` (`0.5 T`), `t4b = k4b` (`0.5 T`) -> 0 free! Wait: need 3rd wire for `t5c`!
    #               Can we pay `~s7_2 & s6_2 & (k5a ^ k5b ^ k5c)` with 2 free wires?!
    #               Wait: `w128_a` is STILL ALIVE (`3 live`: `w128_a, r0_a, r1_a`)!
    #               If we compute `tL = (~s7_2 & s6_2)` (`0.5 T`, 1 free) -> `tL * k5a` (`0.5 T`), `tL * k5b` (`0.5 T`), erase `tL` (`0 T`),
    #               Still need `~s7_2 * s6_2 * maj(s5_2, k4a, k4b)`!
    #               Wait: `maj(s5_2, k4a, k4b) = s5_2 ^ ((k4a^s5_2) & (k4b^s5_2))`!
    #               With 2 free wires: `tL = (~s7_2 & s6_2)` (1 wire), `t4a = k4a` (2nd wire), STILL need `k4b`!
    #               INSTEAD: **DO NOT `hmr(k7c)` BEFORE `hmr(w128_a)`? NO, `k7c` DEPENDS ON `w128_a`!**
    #               WAIT A SECOND!! Look at `~s7_2 & s6_2 & maj(s5_2, k4a, k4b)`:
    #               Why did `k7c` depend on `k6c`? ONLY because we combined `k6c` with `s7_2`!
    #               WHAT IF WE **SWAP `w128_a` AND `k6c`** AT STEP 1-6 (so `k7b = maj(s7_1, r7[3], k6c)` AND `k7c = (s7_1^r7[3]^k6c) | w128_a`, AND WE ERASE `k6c` BY `erase_prod` RIGHT AFTER `k7c`!!)?!
    #               WAIT — CHECK THAT!!
    #               - `k7c = s7_2_k6c | w128_a = w128_a ^ (~w128_a & (s7_1 ^ r7[3] ^ k6c))`!
    #               - THEN **`k7b = maj(s7_1, r7[3], k6c)`** (DOES NOT DEPEND ON `w128_a` AT ALL!!)!
    #               - SO WE CAN ERASE `k6c` (`0.00 T`!) AND `w64_0` (`1.00 T`!) **AFTER `k7b` AND `k7c`**, AND THEN `k7b` AND `k7c` STILL NEED ERASING...
    #   WAIT A SECOND!! LOOK AT `mk7c` ABOVE AGAIN!
    #   WE *DO* HAVE A 3RD FREE WIRE IF WE COMPUTE `k7c` = `~(~s7_2 & ~k6c)` AND **`r1_a = maj(v6_1, k7b, k7c)`**...
    #   Wait: why did we have only 2 free wires at `mk7c`? Because `r0_a, r1_a, w128_a` were 3 live wires!
    #   WHAT IF WE PAY `mk7c` **BEFORE** `r1_a`? No, `k7c` IS an input to `r1_a`!
    #   WAIT: Look at `~s7_2 * s6_2 * (k4a^s5_2) * (k4b^s5_2)` — remember `k4b = s4_1 & r4[3]`!
    #   `k4a = maj(r4[0], r4[1], r4[2])` and `k4b = s4_1 & r4[3]`!
    #   HOLD EVERYTHING!! CHECK `(k4a ^ s5_2) & (k4b ^ s5_2)`!!
    #   `maj(s5_2, k4a, k4b) = (s5_2 & (k4a ^ k4b)) ^ (k4a & k4b)`!
    #   1) **`s5_2 & k4a`**: compute `tL = (~s7_2 & s6_2)` (1 wire), `pay_prod3(tL, s5_2, ...)`? Wait: `tL2 = tL & s5_2` (2nd wire!), then **`pay_lin_x_maj(tL2, r4[0..2])` (1 CCZ, 0 EXTRA WIRES!!)**!!
    #   2) **`s5_2 & k4b`**: `k4b = s4_1 & r4[3]`! With `tL2 = ~s7_2 & s6_2 & s5_2` (1 wire), **`pay_prod3(tL2, s4_1, r4[3])` (1 CCZ, 0 EXTRA WIRES!!)**!!
    #   3) **`k4a & k4b`**: REMEMBER WHAT `k4a & k4b` IS!!
    #      `k4a = maj(r4[0], r4[1], r4[2])` and `k4b = (r4[0]^r4[1]^r4[2]) & r4[3]`!
    #      CHECK ALL 8 VALUES OF `(r4[0], r4[1], r4[2])`:
    #      - popcount 0: k4a=0, s4_1=0 -> k4a & s4_1 = 0
    #      - popcount 1: k4a=0, s4_1=1 -> k4a & s4_1 = 0
    #      - popcount 2: k4a=1, s4_1=0 -> k4a & s4_1 = 0
    #      - popcount 3: k4a=1, s4_1=1 -> k4a & s4_1 = 1!
    #      **SO `k4a & k4b == r4[0] & r4[1] & r4[2] & r4[3]` (JUST A 4-BIT AND!!)**!!
    #      With `tL = ~s7_2 & s6_2` (1 wire) and `t01 = r4[0] & r4[1]` (2nd wire):
    #      Compute `t012 = t01 & r4[2]`? No, `t4_0123` = `r4[0] & r4[1]` (1 wire), `tL01 = tL & t01`? Wait:
    #      Compute `t01 = r4[0] & r4[1]` (`0.5 T`), `t23 = r4[2] & r4[3]` (`0.5 T`) -> NO, we already hold `tL`!
    #      Instead: AFTER erasing `tL`, we have **2 FREE WIRES**:
    #      `t01 = compute_prod(r4[0], r4[1], cond=mk7c)` (1 wire), `t23 = compute_prod(r4[2], r4[3], cond=mk7c)` (2nd wire) ->
    #      NO, we need `tL & t01 & t23` (4-way CCZ)! Still need `t012 = t01 & r4[2]`!
    #      WAIT: compute `t01` (1), `tL = ~s7_2 & s6_2` (2), erase `t01`? No!
    #      Just test it cleanly! Let's see!
    apply_lin(c, w128_a, s7_1 ^ r7[3])
    s7_2 = w128_a
    k7c = compute_prod(c, CONST ^ wbit(s7_2), CONST ^ wbit(k6c))  # 1 AND (5 live: w64_0, s7_2, v6_1, k6c, k7c)
    c.x(k7c)
    erase_prod(c, s6_2, wbit(w64_0), k6c)                   # 0 AND!! (4 live: w64_0, s7_2, v6_1, k7c)
    mw64 = c.hmr(w64_0); c.free_([w64_0])                   # 1.0 T!  (3 live: s7_2, v6_1, k7c; 2 FREE!)
    pay_maj(c, r5[0], r5[1], r5[2], mw64)
    pay_maj(c, s5_1, r5[3], r5[4], mw64)
    pay_k5c(mw64)

    apply_lin(c, s7_2, s7_1 ^ r7[3])                        # back to w128_a!
    k7b = compute_maj(c, s7_1, r7[3], wbit(w128_a))         # 1 AND (4 live: w128_a, v6_1, k7c, k7b; 1 FREE!)
    r1_a = compute_maj(c, wbit(v6_1), wbit(k7b), wbit(k7c)) # 1 AND (5 live: w128_a, r0_a, k7c, k7b, r1_a)
    c.cx(k7b, v6_1); c.cx(k7c, v6_1)
    r0_a = v6_1
    erase_maj(c, s7_1, r7[3], wbit(w128_a), k7b)            # 0 AND!! (4 live: w128_a, r0_a, k7c, r1_a; 1 FREE!)

    # Now erase k7c = s7_2 ^ (~s7_2 & s6_2 & (k5a ^ k5b ^ k5c)) WHILE w128_a is alive!
    # Wait: s7_2_mask = s7_1 ^ r7[3] ^ wbit(w128_a).
    # We have 2 FREE WIRES after hmr(k7c)!
    # Check: can we pay `~s7_2 * s6_2 * r4[0] * r4[1] * r4[2] * r4[3]` with 2 free wires?!
    # YES!! Compute `tA = (~s7_2 & s6_2)` (1st wire), NO — `tA` uses `~s7_2, s6_2`, so 6-way product needs 2 temps?
    # Wait: 6-way product (x0*x1*x2*x3*x4*x5) with 2 free wires:
    #   t1 = x0 & x1 (wire 1), t2 = t1 & x2 (wire 2) -> can't erase t1!
    #   WAIT: CCZ takes **3** inputs!! So 2 wires -> t1 = x0 & x1 (1), t2 = x2 & x3 (2) -> CCZ(t1, t2, x4) only does 5-way!
    #   6-way NEEDS 3 wires — WHICH WE HAVE IF WE ERASE `w128_a`? No, `~s7_2` uses `w128_a`!
    #   HOLD ON!! Look at `~s7_2 & s6_2 & k5c`!
    #   Notice: `k5c = maj(s5_2, k4a, k4b) = (s5_2 & k4a) ^ (s5_2 & k4b) ^ (k4a & k4b)`!
    #   What is `r4[0] & r4[1] & r4[2] & r4[3]`?!
    #   `r4[0] = ~(b0^b6)`, `r4[1] = ~(b1^b5)`, `r4[2] = ~(b2^b4)`, `r4[3] = ~L[4]`!
    #   We DO have a 3rd free wire if we DO NOT hold `r1_a` yet? No, `r1_a` needed `k7c`!
    #   WAIT: HOW ABOUT `hmr(k7c)` WITH **t1 = s6_2 & r4[3]** (1 wire), `t2 = r4[0] & r4[1]` (2nd wire) -> still 5-way (`~s7_2 * t1 * t2 * r4[2]` = 4-way -> need 3rd wire!).
    #   **AHA!! SOLUTION: COMPUTE `k7a` FIRST, OR DON'T OVERWRITE `v6_1` WITH `r0_a` BEFORE `k7c`? NO — JUST USE THE ALREADY-PROVEN `k5c` PAY!!**
    #   WAIT A SECOND!! WHY DID WE NEED 6-WAY?! ONLY BECAUSE `k7c` HAD `w64_0` INSIDE IT!
    #   IF WE SWAP `k7b` AND `k7c` — I.E., PUT `k6c` INTO `k7b = maj(s7_1, r7[3], k6c)` AND `k7c = (s7_1^r7[3]^k6c) | w128_a` — NO, STILL `k6c * w128_a`!
    #   WAIT: WHAT IF WE SIMPLY **DO NOT ERASE `w64_0`**, INSTEAD **ERASE `w128_a` FIRST**?!
    #   Wait: `k7c` uses `s7_2` (which uses `w128_a`).
    #   HOLD EVERYTHING!! **LOOK AT `r1_a = maj(v6_1, k7b, k7c)`!**
    #   We have 5 wires: `w128_a, r0_a, r1_a, k7c` (4 live, 1 FREE)!
    #   To pay `mk7c` (2 FREE wires after `hmr(k7c)`), we ONLY need 3 free wires for the SINGLE term `~s7_2 & s6_2 & r4[0] & r4[1] & r4[2] & r4[3]`!
    #   WAIT: CHECK IF **`r4[0] & r4[1] & r4[2] & r4[3]`** IS EVEN NEEDED! NO, IT CAN BE 1!
    #   WAIT: CAN WE COMPUTE `t_all = ~s7_2 & s6_2 & r4[0] & r4[1] & r4[2] & r4[3]` WITH **2 FREE WIRES** USING `c.ccx` ON A **BORROWED DIRTY WIRE** (`r0_a` OR `r1_a` — WHICH ARE NOT IN `~s7_2, s6_2, r4`!!)??
    #   **YES!! DIRTY-ANCILLA TOGGLE TRICK (`CCX` INTO `r0_a`, `CCZ`, `CCX` INTO `r0_a`!!)!!**
    #   CHECK THAT!!
    #   Let `d = r0_a` (a dirty wire NOT in `~s7_2, s6_2, r4`!).
    #   Let `t1 = compute_prod(~s7_2, s6_2, cond=mk7c)` (1st free wire), `t2 = compute_prod(r4[0], r4[1], cond=mk7c)` (2nd free wire)!
    #   We want `(-1)^(mk7c * t1 * t2 * r4[2] * r4[3])`!
    #   - Toggle `d ^= (t2 & r4[2])` via `CCX(t2, r4[2], d)` (under `mk7c` ->Wait: `c.push_cond(mk7c); c.ccx(t2, r4[2], d); c.pop_cond()` -> 0.5 T!)
    #   - `pay_prod3(wbit(t1), wbit(d), r4[3], mk7c)` (0.5 T!)
    #   - Toggle `d ^= (t2 & r4[2])` back (0.5 T!)
    #   - Cancel the dirty offset `d_orig`: `pay_prod3(wbit(t1), wbit(d), r4[3], mk7c)` (0.5 T!)
    #   Check phase: `(-1)^(t1 * (d ^ (t2&r4[2])) * r4[3]) * (-1)^(t1 * d * r4[3]) = (-1)^(t1 * t2 * r4[2] * r4[3])`!!
    #   **100% EXACT!! ZERO EXTRA CLEAN WIRES!!**
    mk7c = c.hmr(k7c); c.free_([k7c])
    s7_2m = s7_1 ^ r7[3] ^ wbit(w128_a)
    pay_lin(c, s7_2m, mk7c)
    tL = compute_prod(c, CONST ^ s7_2m, s6_2, cond=mk7c)     # 0.5 T (1st free wire)
    pay_lin_x_maj(c, wbit(tL), r5[0], r5[1], r5[2], mk7c)    # 0.5 T
    pay_lin_x_maj(c, wbit(tL), s5_1, r5[3], r5[4], mk7c)     # 0.5 T
    # tL * k5c = tL * s5_2 * (k4a ^ k4b) ^ tL * r4[0] * r4[1] * r4[2] * r4[3]:
    tLs = compute_prod(c, wbit(tL), s5_2, cond=mk7c)         # 0.5 T (2nd free wire)
    pay_lin_x_maj(c, wbit(tLs), r4[0], r4[1], r4[2], mk7c)   # 0.5 T
    pay_prod3(c, wbit(tLs), s4_1, r4[3], mk7c)               # 0.5 T
    erase_prod(c, wbit(tL), s5_2, tLs, cond=mk7c)            # 0 T
    # Now tL * r4[0] * r4[1] * r4[2] * r4[3] using dirty wire r0_a!
    t01 = compute_prod(c, r4[0], r4[1], cond=mk7c)           # 0.5 T (2nd free wire)
    # Toggle r0_a ^= (t01 & r4[2]) under cond mk7c!
    c.push_cond(mk7c)
    # Evaluate t01 & r4[2] into r0_a:
    v2 = mask_vars(r4[2]); c2b = bool(r4[2] & CONST)
    p2 = v2[0]
    for q in v2[1:]: c.cx(q, p2)
    if c2b: c.x(p2)
    c.ccx(t01, p2, r0_a)
    if c2b: c.x(p2)
    for q in reversed(v2[1:]): c.cx(q, p2)
    c.pop_cond()
    pay_prod3(c, wbit(tL), wbit(r0_a), r4[3], mk7c)          # 0.5 T
    c.push_cond(mk7c)
    for q in v2[1:]: c.cx(q, p2)
    if c2b: c.x(p2)
    c.ccx(t01, p2, r0_a)
    if c2b: c.x(p2)
    for q in reversed(v2[1:]): c.cx(q, p2)
    c.pop_cond()
    pay_prod3(c, wbit(tL), wbit(r0_a), r4[3], mk7c)          # 0.5 T
    erase_prod(c, r4[0], r4[1], t01, cond=mk7c)              # 0 T
    erase_prod(c, CONST ^ s7_2m, s6_2, tL, cond=mk7c)        # 0 T

    # NOW ERASE w128_a (= v5_1 ^ k6a ^ k6b) WITH **3 FREE WIRES**!
    mw128 = c.hmr(w128_a); c.free_([w128_a])
    pay_maj(c, r6[0], r6[1], r6[2], mw128)                   # 0 T!
    pay_maj(c, s6_1, r6[3], r6[4], mw128)                    # 0 T!
    # Pay v5_1 = maj(k5a, k5b, k5c) using 3 free wires (2.5 T!):
    t4a = compute_maj(c, r4[0], r4[1], r4[2], cond=mw128)    # 0.5 T
    t4b = compute_prod(c, s4_1, r4[3], cond=mw128)           # 0.5 T
    t5c = compute_maj(c, s5_2, wbit(t4a), wbit(t4b), cond=mw128)  # 0.5 T
    erase_prod(c, s4_1, r4[3], t4b, cond=mw128)              # 0 T
    erase_maj(c, r4[0], r4[1], r4[2], t4a, cond=mw128)       # 0 T
    t5a = compute_maj(c, r5[0], r5[1], r5[2], cond=mw128)    # 0.5 T
    t5b = compute_maj(c, s5_1, r5[3], r5[4], cond=mw128)     # 0.5 T
    pay_maj(c, wbit(t5a), wbit(t5b), wbit(t5c), mw128)       # 0 T
    erase_maj(c, s5_1, r5[3], r5[4], t5b, cond=mw128)        # 0 T
    erase_maj(c, r5[0], r5[1], r5[2], t5a, cond=mw128)       # 0 T
    t4a = compute_maj(c, r4[0], r4[1], r4[2], cond=mw128)    # 0.5 T (Wait: need k4a,k4b to erase t5c! +1.0 T!)
    t4b = compute_prod(c, s4_1, r4[3], cond=mw128)           # 0.5 T
    erase_maj(c, s5_2, wbit(t4a), wbit(t4b), t5c, cond=mw128)
    erase_prod(c, s4_1, r4[3], t4b, cond=mw128)
    erase_maj(c, r4[0], r4[1], r4[2], t4a, cond=mw128)

    # Finally compute k7a (pure data @256) and return (r0_a, r1_a, k7a) where sum = r0_a + 2*r1_a + k7a!
    # Wait: let's return (r0_a, r1_a, k7a) (3 wires, 2 FREE!) — NO c01, NO r2 needed!
    k7a = compute_maj(c, r7[0], r7[1], r7[2])                # 1 AND (3 live: r0_a, r1_a, k7a; 2 FREE!)
    return r0_a, r1_a, k7a

def mask_vars(m):
    return [q for q in range(35) if (m >> q) & 1]

def main():
    curves = json.loads((CURVE / "verified_3133452_curves.json").read_text())
    c7 = next(x for x in curves if x["name"] == "T1_j61_L7_D16h_4q2and")
    meta = c7["meta"]
    res7 = build_table(meta["L"], meta["D"], meta["keep_half"], meta["max_i"], meta["cubic"], meta["ub"], meta["step4"])
    arrs = [x for x in res7 if isinstance(x, np.ndarray) and len(x) == 8192]
    f_even7 = arrs[1] if len(arrs) > 1 and np.all((arrs[1] & 1) == 0) else arrs[0]
    H7_pos = (f_even7 >> 1) + 1
    db7 = load_front_db("j6_1")
    p7 = np.unique(db7["p"].astype(np.int64))
    T = p7 >> 7; L = p7 & 127
    h = H7_pos[T + 4096]; C = (L + h) >> 7; L_out = (L + h) & 127; T_new = T + C
    Mn = np.where(T_new < 0, ~T_new, T_new)
    A7n = Mn >> 5
    b7 = [(A7n >> i) & 1 for i in range(7)]
    hi_A7 = (A7n >> 3) + (1 - (b7[4]^b7[6])) + 2*(1 - (b7[5]^b7[6]))
    expect_c256 = (C >> 1) - hi_A7 + 6
    assert expect_c256.min() >= 0 and expect_c256.max() <= 4

    c = core.Tape(35)
    c.reclaim(range(22, 31))
    c.free_([21])
    c.tag("C256_FAST")
    r0, r1, k7a = build_l7_c256_rec_fast(c, list(range(13)), list(range(13, 20)), wbit(20) ^ wbit(0))
    print(f"[L=7 c256_rec_fast] peak={c.peak}, exp_T={c.toffolis_exp():.3f}, free_left={len(c.free)}")
    sl = slice(0, 65536)
    sim = core.K.Sim(len(p7[sl]), 35, seed=303)
    sim.set_word(range(13), T_new[sl])
    sim.set_word(range(13, 20), L_out[sl])
    sim.q[20] = (T[sl] & 1).astype(bool)
    sim.q[21] = False
    sim.run(c.ops)
    got = sim.q[r0].astype(np.int64) + 2 * sim.q[r1].astype(np.int64) + sim.q[k7a].astype(np.int64)
    assert np.array_equal(got, expect_c256[sl]), f"mismatch={np.sum(got != expect_c256[sl])}"
    assert not sim.sign.any(), f"sign errors={np.sum(sim.sign)}"
    print("  c256_rec_fast EXACT VALUE & ZERO SIGN VERIFIED on 65536 legal P!!")

if __name__ == "__main__":
    main()
