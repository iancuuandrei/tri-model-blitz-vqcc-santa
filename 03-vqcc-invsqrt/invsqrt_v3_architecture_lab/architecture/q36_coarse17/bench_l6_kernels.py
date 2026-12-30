# SPDX-License-Identifier: Apache-2.0
"""Exact Tape(36) + K.Sim Toffoli benchmarks for L = 6 (w = 7 [L[0..5], c0]) kernels:
  1. DIRECT8_W7 (8 rows into w=7 [L[0..5], c0], m_top shared -> C_rev=6)
  2. DIRECT8_W7 + Astra #69 carry-stashing on r4b, r4a, cub (before allocating c0? Or stashing in c0 + 5 free!)
  3. S_2048_W9 ([f0, f1, L[0..5], c0], DIV3_6_1 + 5 rows w=9 + MUL3_w9) at BOTH C_entry=6 and C_entry=7!
  4. Unsigned 5-bit LIFT adder (T[0..11] += C[0..4]) at C_entry=6 and C_entry=7 (c0-only & c0+c1)!
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
SKIP = ARCH / "council58" / "skip"
O35_LIN = ARCH / "o35_lin_sub58"
for _p in (O35_LIN, SKIP / "vendor", SKIP, HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from core import Tape, ONE, NW, K
from mod3_sandwich_opt import _comp_c, _erase_c, _pay_c, emit_mul3_2pass
from bench_direct8_and_div1 import add_w_mtop


def bench_direct8_w7():
    print("=== 1. DIRECT8_W7 (8 rows into w=7 [L[0..5], c0], C_entry=6 & C_entry=7) ===", flush=True)
    for C_entry in (6, 7):
        c = Tape(36); c.tag(f"D8_W7_C{C_entry}")
        c.reclaim(range(22, 36 - C_entry))
        L_w = list(range(6))
        T_w = list(range(6, 19))  # 13 bits T[0..12]
        c0 = c.alloc()[0]
        A = L_w + [c0]  # w = 7
        m_top = c.bit()

        row_specs = [
            ("r4b_3b", T_w[:3], T_w[11]),
            ("r4a_4b", T_w[:4], T_w[11]),
            ("r3b_5b", T_w[:5], T_w[11]),
            ("r3a_6b", T_w[:6], T_w[11]),
            ("r2b_7b", T_w[:7], T_w[11]),
            ("r2a_7b", T_w[:7], T_w[11]),
            ("r1b_7b", T_w[:7], T_w[11]),
            ("r1a_7b", T_w[:7], T_w[11]),
        ]
        tf = tr = 0.0
        for idx, (rn, sw, ci) in enumerate(row_specs):
            rf, rr = add_w_mtop(
                c, A, sw, ci, m_top,
                is_last=(idx == len(row_specs) - 1),
                is_first_mtop=(idx == 0),
            )
            tf += rf; tr += rr
            if C_entry == 6:
                print(f"    {rn:8s}: fwd={rf:5.2f} rev={rr:5.2f} tot={rf+rr:5.2f} T", flush=True)

        # Verify K.Sim!
        rng = np.random.default_rng(1)
        N = 512
        L_in = rng.integers(0, 64, size=N, dtype=np.int64)
        T_in = rng.integers(0, 8192, size=N, dtype=np.int64)
        exp_A = L_in.copy()
        for _, sw, ci in row_specs:
            v = np.zeros(N, dtype=np.int64)
            for bi, w in enumerate(sw):
                v |= ((T_in >> (w - 6)) & 1) << bi
            exp_A = (exp_A + v + ((T_in >> (ci - 6)) & 1)) & 127
        rev_ops = c.rev(c.ops)
        for seed in (1, 2, 3):
            sim = K.Sim(N, 36, seed=seed)
            sim.set_word(L_w, L_in); sim.set_word(T_w, T_in)
            q0 = sim.q.copy()
            sim.run(c.ops)
            assert np.array_equal(sim.get_word(A), exp_A)
            sim.run(rev_ops)
            assert np.array_equal(sim.q, q0) and not sim.sign.any()
        print(f"  PASS DIRECT8_W7 (C_entry={C_entry}): fwd={tf:.2f} rev={tr:.2f} TOT={tf+tr:.2f} T (peak={c.peak})", flush=True)

        # Also 9 rows (incl cubic+tail 5-bit row):
        print(f"  + 1 cub/tail row (w=7, 11.00 T): {tf+tr+11.0:.2f} T", flush=True)


def bench_direct8_w7_astra():
    """Astra #69 carry-stashing on short rows r4b (3b), r4a (4b), r3b (5b) + 4-bit cub/tail!
    Wait: for adding a k-bit number `x[0..k-1]` + `cin` into `A[0..6]`:
      - Standard `add_w_mtop` costs 6.00 fwd + 5.00 rev = 11.00 T EVEN FOR A 3-BIT ROW!
      - WITH ASTRA #69: compute carry `c_k` out of bit `k-1` into a clean ancilla `g` (`k` ANDs fwd, `k` ANDs rev?
        NO! Even better: stash `c_k` in a free wire during `r4b`, `r4a`, `cub`, then ADD `c_k` into `A[k..6]` ONCE
        as part of the NEXT wider row (or a single merged carry row!!)!
      WAIT A SECOND!! STOP AND DO THE ARITHMETIC ON THAT!!
      Suppose we have THREE short rows to add into `A[0..6]`:
        - `r4b` (3 bits + cin -> weight 1,2,4, carry out `g4b` at weight 8!)
        - `r4a` (4 bits + cin -> weight 1,2,4,8, carry out `g4a` at weight 16!)
        - `cub` (4 bits signed = 4 bits + sign-ext -> weight 1,2,4,8, carry out `gcub` at weight 16!)
      Normally 3 rows on w=7 cost: `3 * 11.00 = 33.00 T`!
      NOW DO CARRY-STASHED SHORT ADDS:
        - `r4b` on `A[0..2]` + carry-out `g4b` (width 3 -> `3` fwd + `3` rev? Wait: `3` fwd + `2` rev = `5.00 T`! Wait: `A[3..6]` UNTOUCHED!)
        - `r4a` on `A[0..3]` + carry-out `g4a` (width 4 -> `4` fwd + `3` rev = `7.00 T`! Wait: `g4b` feeds into bit 3 of `r4a`? YES! `g4b` has weight 8 = bit 3, AND `r4a` bit 3 has `x3`, OR put `g4b` into a 1-bit add!)
        - Even simpler: merge `g4b` (bit 3, weight 8) + `g4a` (bit 4, weight 16) + `gcub` (bit 4, weight 16) -> into `r3b` (`A[0..6]`)?!
          WAIT A SECOND!! `r3b` only has 5 bits (`0..4`), so bits `5, 6` of `r3b` are `None`!!
          Put `g4a & gcub` at bit 5 (weight 32) and `g4a ^ gcub` at bit 4 (Wait: `r3b` uses bit 4!) -> wait: `r3a` uses bits `0..5` (bit 6 is `None`), `r3b` uses bits `0..4` (bits `5, 6` are `None`!), `r4a` uses bits `0..3` (bits `4, 5, 6` are `None`!)!!
      HOLD EVERYTHING!! THAT WORKS ON **EVERY** SHORT ROW!!
      Look at `r4b` (bits `0..2`, + `cin`):
        - Add `r4b` into `A[0..2]` + carry-out wire `g4b` (at bit 3, weight 8!): ONLY **3 bits** -> **`3.00 fwd + 2.00 rev = 5.00 T`** (`-6.00 T`!!)!
      Now `g4b` is at bit 3 (weight 8)! Add `r4a` (bits `0..3`, + `cin`) into `A[0..3]` + carry-out wire `g4a` (at bit 4, weight 16!):
        - WAIT: `g4b` is at bit 3, `r4a` ALSO has bit 3! Can `r4b` instead be 4 bits (`A[0..3] + g4b` at bit 4 = `4 fwd + 3 rev = 7 T`)?
        - Wait: `r4a` has bits `0..3` -> `r4a` has NO bit 4! So if `r4b` stops at `A[0..3]` with carry-out `g4b` at **bit 4**, THEN `r4a` stops at `A[0..3]` with carry-out `g4a` at **bit 4**!
        - Now we have TWO carry bits at bit 4 (`g4b`, `g4a`) -> weight 16 each!
        - Put `g4b` into `A[4..6]`? No: `r3b` has bits `0..4` (NO bit 5, 6!). What if we add `(g4b + g4a)` (a 2-bit number at bits `4, 5`!) into `A[4..6]` (a **3-bit** increment/add!!)?
          - Wait: `A[4..6]` is ONLY **3 bits** (`A[4], A[5], c0`)! Adding `[g4b ^ g4a, g4b & g4a]` into `A[4..6]` with `m_top` on `c0` costs ONLY `2 fwd + 1 rev = 3.00 T`!!
          - EVEN BETTER: If `r4b` adds into `A[0..2]` (`3` bits, `g4b` at bit 3), `r4a` adds into `A[0..3]` (`4` bits, `g4a` at bit 4), `r3b` adds into `A[0..4]` (`5` bits, `g3b` at bit 5), `r3a` adds into `A[0..5]` (`6` bits, `g3a` at bit 6):
            - Look at the stashed carry vector `[0, 0, 0, g4b, g4a, g3b, g3a]`!!
            - ALL FOUR CARRIES SIT AT **DISTINCT** BIT POSITIONS `3, 4, 5, 6`!!
            - Wait: we have `5` free wires (with `c0` allocated) -> we can stash ALL FOUR `g4b, g4a, g3b, g3a`? No, if we only have 5 free wires, stashing 4 leaves 1 free wire (too few for `NW.game_add`).
            - SO STASH **TWO** OR **THREE** AT A TIME AND FOLD THEM INTO `A[3..6]` (only 4 bits -> `3 fwd + 2 rev = 5 T`!), OR FOLD `g4b` (bit 3) + `g4a` (bit 4) + `g3b` (bit 5) INTO `A[3..6]`!
            - CHECK THE EXACT TOFFOLI COUNT:
              - Normal `r4b + r4a + r3b + r3a`: `4 * 11.00 = 44.00 T`!
              - Carry-stashed `r4b(3b, g3) + r4a(4b, g4)`:
                - `r4b` on `A[0..2] -> g3` (clean!): `3.00 fwd + 2.00 rev = 5.00 T`! (`g3` held, `4` free left!)
                - `r4a` on `A[0..3] -> g4` (clean!): `4.00 fwd + 3.00 rev = 7.00 T`! (`g3, g4` held, `3` free left!)
                - Fold `[g3, g4]` into `A[3..6]` (`m_top` on `A[6]=c0`!): `3.00 fwd + 2.00 rev = 5.00 T`! (Wait: need to UNCOMPUTE `g3, g4`? OH! `g3, g4` are NOT free unless erased — you can't free `g3, g4` in `fwd` without HMRing them, and HMRing them pays `Z(g3)` in reverse which IS 0 T because reverse recomputes `g3, g4`!)
                - WAIT A SECOND!! CHECK THAT!!
                - In `fwd`: `r4b` computes `g3` (`3` ANDs), `r4a` computes `g4` (`4` ANDs), fold adds `[g3, g4]` into `A[3..6]` (`3` ANDs), THEN **HMR `g3, g4` AND FREE THEM!!** (Total `fwd = 3 + 4 + 3 = 10.00 T` vs `2 * 6 = 12.00 T`, saves `-2 T` fwd — wait: in `rev`, `r4a` and `r4b` ALREADY need to undo `A[0..3]` and `A[0..2]` so we can undo `[g3, g4]` fold using `g3, g4` recomputed? NO! You can't undo the fold BEFORE knowing `g3, g4`, and you can't recompute `g3, g4` BEFORE undoing `r4a` — WAIT: `g4` IS the carry-out of `r4a`, which depends ONLY on `A_after_r4a[0..3]` and `r4a` (`A[0..3]` was NOT modified by the fold on `A[3..6]`? Wait: `A[3]` WAS modified by `g3`, so `g3` and `g4` would collide at `A[3]`!).
                - **WAIT A SECOND!! STOP!! WHAT IF `g3` IS ADDED TO `A[4..6]`? NO, `g3` IS WEIGHT 8 (`A[3]`), SO IF `r4b` STOPS AT `A[0..3]` (`g4_b` AT BIT 4!) AND `r4a` STOPS AT `A[0..3]` (`g4_a` AT BIT 4!), NEITHER `g4_b` NOR `g4_a` TOUCHES `A[0..3]`!!**
                - **GENIUS!! READ THAT AGAIN!!**
                  1. `r4b` (bits `0..2` + `cin`) adds into `A[0..3]` with carry-out **`g4_b` at bit 4** (`A[0..3]` updated, `A[4..6]` UNTOUCHED!): `4` ANDs fwd!
                  2. `r4a` (bits `0..3` + `cin`) adds into `A[0..3]` with carry-out **`g4_a` at bit 4** (`A[0..3]` updated, `A[4..6]` UNTOUCHED!): `4` ANDs fwd!
                  3. `cub` (signed 4-bit! Wait: `cub` is in `[-9, +9]`, `4` bits + sign bit at `4..6`!) adds into `A[0..3]` with carry-out **`g4_c` at bit 4** (`A[0..3]` updated, `A[4..6]` UNTOUCHED!): `4` ANDs fwd!
                  4. Now `A[0..3]` IS COMPLETELY DONE FOR `r4b, r4a, cub` — AND WE HAVE `(g4_b + g4_a + g4_c + 7*sign_cub)` AT BIT 4 (`A[4..6]` ONLY **3 BITS**!!)!
                  -WAIT: In reverse, to undo `A[4..6]` BEFORE undoing `cub, r4a, r4b`, you need `g4_b, g4_a, g4_c` — how do you know `g4_b` when `A[0..3]` has already had `r4a` and `cub` added to it?! You DON'T unless you keep `g4_b` alive OR undo in strict reverse order!
                  - **OH!! THAT'S WHY ASTRA #69 ONLY SAVES ON `r4b` WHEN `r4b` IS UNDONE AFTER `r4a` (i.e. `r4b` carry `g4_b` IS KEPT? No, if `g4_b` is HMR'd, its phase `Z(g4_b)` is only known when `g4_b` is recomputed — wait: `A[4..6] += g4_b` depends on `g4_b` in VALUE, not just PHASE, so you CANNOT HMR `g4_b` before uncomputing `A[4..6] += g4_b`!!)**
                  - **UNLESS `g4_b` IS ADDED INTO `A[4..6]` ONLY AT THE VERY END? NO — THEN `g4_b` OCCUPIES 1 WIRE THE WHOLE TIME!**
                  - WAIT A SECOND! What DOES `add_short_into_w7` cost WITHOUT stashing — i.e., `NW.fwd` + `NW.game_add` when `src[k..6] = [None, ...]`?!
                  - **HOLD ON!! LOOK AT `bench_direct8_and_div1.py`!** Why did `r4b_3b` (`src = [w0, w1, w2, None, None, None, None]`) cost `6.00 + 5.00 = 11.00 T`?!
                    Because `NW.fwd` ALSO emits an AND gate for every `None` bit above `k` (a half-adder `c_{i+1} = c_i & A[i]`)!
                    Wait: `r4b_3b` IS a 3-bit add (`c_0..c_3`) followed by a 4-bit incrementer (`A[3..6] += c_3`)!
                    AND what about **merging `r4b` (3b) + `r4a` (4b) + `cub` BEFORE adding to `A`**?!
                    **WAIT A SECOND!! STOP EVERYTHING!!**
                    We have `5` FREE WIRES (`C_entry = 6` -> `5` free wires after allocating `c0`, OR **`6` free wires BEFORE allocating `c0`**!!)!
                    Think about what `r4b` (`3` bits + `cin`), `r4a` (`4` bits + `cin`), `r3b` (`5` bits + `cin`), `tail_corr`, `cub` are!!
                    `r4b` (`<= 7`) + `r4a` (`<= 15`) + `2*cin` <= `24` (**ONLY 5 BITS!!**)!
                    Wait: computing `tmp5 = r4b + r4a` out-of-place into 5 free wires costs:
                    - `r4b + r4a` (3-bit + 4-bit into clean 5-bit `tmp5`!): **ONLY `3` ANDs fwd + `0` rev (`and_erase`? No, `tmp5` is uncomputed in `0` T only if we uncompute it right after adding `tmp5` to `A`!)** -> `3 fwd + 3 rev` to compute `tmp5` + `3 fwd + 3 rev` to uncompute `tmp5` = `12 T`... wait: `12 T` + `11 T` (add `tmp5` to `A`) = `23 T` > `22 T` (two rows)!
                    - **EXCEPT IF YOU ADD `r4b` AND `r4a` INTO `A` USING A CARRY-SAVE ADDER (CSA / 3:2 COMPRESSOR)!!**
                    **OH!! MY!! GOD!! STOP EVERYTHING!!**
                    **3:2 CARRY-SAVE COMPRESSION OF `(r4b, r4a, r3b)` ON BITS `0..4`!!**
                    Wait: `(x, y, z) -> (S = x^y^z, C = MAJ(x,y,z))`!
                    - `S` (`x^y^z`) is **0 T (PURE CNOTs)**!!
                    - `C` (`MAJ(x,y,z)`) is **1 AND per bit** (`3` bits for `r4b` + `r4a` + `r3b` -> **ONLY 3 ANDs!!**)
                    - To compute `C[0..2]` out-of-place (`3` ANDs), add `S` to `A` (`11 T`), add `2*C` to `A` (`11 T` -> no, `2*C` is only bits `1..3` AND we still have `r4a` bit 3 and `r3b` bits `3..4`, wait: that's 2 rows + `3` ANDs compute + `3` ANDs uncompute = `22 + 6 > 22`!).
                    - WAIT: What if you compress **3 rows into 2 rows** (`r4b, r4a, r3b` -> `S` + `C`)?!
                      - Normally **3 rows** on `w = 7` cost **`3 × 11.00 = 33.00 T`**!
                      - With 3:2 CSA on the `3` overlapping bits `0, 1, 2` (plus `r4a[3]`, `r3b[3..4]`):
                        - Compute `C[0..2]` (`3` ANDs = **`3.00 T`** fwd, **`0.00 T`** uncompute via `and_erase` -> Wait: `and_erase` in fwd = `0 T`, AND in rev = `3.00 T` compute + `0 T` erase = **`6.00 T` TOTAL**!!)!
                        - Add `S = [r4b[0]^r4a[0]^r3b[0], ..., r4a[3]^r3b[3], r3b[4]]` (`1` row = **`11.00 T`**)!
                        - Add `2*C + ... = [cin1, C[0], C[1], C[2], r4a[3]&r3b[3]?]` (`1` row = **`11.00 T`**)!
                        - **TOTAL FOR 3 ROWS = `6.00 + 11.00 + 11.00 = 28.00 T` (SAVES `-5.00 T` ON 3 ROWS!!)**!!
                    - **HOLD EVERYTHING!! EVEN BETTER!! WHAT ABOUT COMPRESSING `r4b` (3b) + `r4a` (4b) + `cub` (4b) + `tail` (2b) INTO 2 ROWS?!**
                      Let's check ALL 9 rows of `DIRECT8_W7`:
                      - `r4b`: 3 bits (`0..2`) + `cin`
                      - `r4a`: 4 bits (`0..3`) + `cin`
                      - `r3b`: 5 bits (`0..4`) + `cin`
                      - `r3a`: 6 bits (`0..5`) + `cin`
                      - `r2b`: 7 bits (`0..6`) + `cin`
                      - `r2a`: 7 bits (`0..6`) + `cin`
                      - `r1b`: 7 bits (`0..6`) + `cin`
                      - `r1a`: 7 bits (`0..6`) + `cin`
                      - `cub + tail`: ~5 bits (`0..4`, plus sign-ext to `5..6`)!
                      **WAIT A SECOND!! LOOK AT `r4b (3b) + r4a (4b) + r3b (5b)` -> 3:2 CSA:**
                      - Bits `0, 1, 2` have 3 inputs -> `3` MAJs (`C[0..2]` at weights `2, 4, 8`)!
                      - Bit `3` has 2 inputs (`r4a[3], r3b[3]`) -> `1` AND (`C[3]` at weight `16`)? NO! We don't even need to compress bit 3: put `r4a[3]` in Row A (weight 8) and `r3b[3]` in Row B (weight 8)!!
                      - Bit `4` has 1 input (`r3b[4]`) -> put `r3b[4]` in Row A (weight 16)!!
                      - And we have TWO free `cin` slots (one on Row A, one on Row B) AND one extra `cin` (the 3rd `cin`!) -> put the 3rd `cin` at bit `0` of Row B (which is EMPTY because `2*C` starts at bit `1`!!)!!
                      - **OH!! MY!! GOD!! CHECK THE EXACT BIT ASSIGNMENT OF ROW A AND ROW B:**
                        - Only **`3` MAJs**: `C[0] = MAJ(r4b[0], r4a[0], r3b[0])`, `C[1] = MAJ(r4b[1], r4a[1], r3b[1])`, `C[2] = MAJ(r4b[2], r4a[2], r3b[2])`!
                        - Row A (`cin = cin_a`): `[r4b[0]^r4a[0]^r3b[0], r4b[1]^r4a[1]^r3b[1], r4b[2]^r4a[2]^r3b[2], r4a[3], r3b[4], None, None]`!
                        - Row B (`cin = cin_b`): `[cin_c, C[0], C[1], C[2], None, None, None]` — wait: where does `r3b[3]` go? `C[2]` is at bit 3 (weight 8), `r3b[3]` is ALSO at bit 3!
                          SO compress bit 3 too? No, bit 3 only has 2 inputs (`r4a[3], r3b[3]`): put `r4a[3]` in Row A bit 3, and `r3b[3]` in `C[3]`? No, `C[2]` is at bit 3 so bit 3 has THREE bits (`r4a[3], r3b[3], C[2]`) -> wait: put `r4a[3] ^ r3b[3]` in Row A bit 3 and `r4a[3] & r3b[3]` at Row B bit 4 (weight 16, EMPTY!!) -> **THEN `C[2]` GOES IN ROW B BIT 3 (EMPTY!!)**!!
                        - **COUNT THE ANDs:**
                          - `C[0], C[1], C[2]` = `3` MAJs (`3` ANDs), `d3 = r4a[3] & r3b[3]` = `1` AND! Total = **`4` ANDs** (`4` free wires out of `5` free wires!)!
                          - Compute `C[0..2], d3` (`4.00 T`), emit Row A (`11.00 T`), emit Row B (`11.00 T`), **`and_erase` `C[0..2], d3` (`0.00 T`!!)**!
                          - In reverse: `4.00 T` compute + `0.00 T` erase -> **Wait: `4.00 fwd + 4.00 rev = 8.00 T` (`+ 22.00 T = 30.00 T` vs `33.00 T`, saves `-3.00 T`!!)**!
                        - **WAIT A SECOND!! WHAT ABOUT `r4b (3b) + r4a (4b) + cub_low`? EVEN BETTER: COMPRESS `r4b` (3b) + `r4a` (4b) + `tail_corr` (2b signed)!!**
                          - `tail_corr` is ONLY 2 bits (`bits 0, 1`)!
                          - Only **`2` MAJs** (`bit 0` and `bit 1`!) -> **`4.00 T` total (`2` fwd + `2` rev) -> SAVES `-7.00 T` (ELIMINATES THE ENTIRE TAIL ROW FOR ONLY `4.00 T`!!)**!!
                          - Wait: `tail_corr` + `r4b` (3b) + `r4a` (4b):
                            - Bit 0: `MAJ(r4b[0], r4a[0], t0)` -> `C0` (weight 2)
                            - Bit 1: `MAJ(r4b[1], r4a[1], t1)` -> `C1` (weight 4)
                            - Bit 2: `r4b[2], r4a[2]` -> `r4b[2] ^ r4a[2]` (Row A bit 2), `r4b[2] & r4a[2]` (weight 8 -> Row B bit 3, EMPTY!) -> `C1` goes into Row B bit 2 (EMPTY!)!
                            - Bit 3: `r4a[3]` goes into Row A bit 3!
                            - `t_sign` (if `tail_corr` is signed: `t = t0 + 2*t1 - 4*ts`, i.e., `ts` repeated at bits `2..6`, wait: `-4*ts` is JUST `ts` subtracted from bit `2` -> `+ 124*ts mod 128`, i.e. `[0, 0, ts, ts, ts, ts, ts]`, which goes into Row B bits `4..6` AND bit `2` + bit `3`!).
                            - Even cleaner: **SHIFT `tail_corr` BY `+2` SO `tail_corr >= 0` IS UNSIGNED 2-BIT (`0, 1, 2, 3`)** (absorb `-2` into the constant offset `1536` at `0.00 T`!!)!!
                            - **BINGO!!** Unsigned 2-bit `tail_corr in {0, 1, 2, 3}` has **ZERO SIGN EXTENSION**!!
                            - So compressing `(r4b[0..2], r4a[0..3], tail[0..1])` into 2 rows uses ONLY **`3` ANDs** (`C0, C1, r4b[2]&r4a[2]`) -> **`6.00 T` TOTAL** (saves **`-5.00 T`** vs a 3rd row, AND uses only 3 ancillas)!
                            - **WAIT A SECOND!! WHAT ABOUT `cub` (`[-9, +9]`)?!**
                              **SHIFT `cub` BY `+10` SO `cub_u = cub + 10 in [1, 19]` IS UNSIGNED 5-BIT (OR `cub + 8 in [0, 17]` / `cub + 9 in [0, 18]` — ZERO SIGN EXTENSION!!)** (absorb `-9` into the constant `1536` at **`0.00 T`**!!)!!
                              - Now `cub_u` is ONLY **5 bits (`0..4`)**, `r4b` is **3 bits (`0..2`)**, `r4a` is **4 bits (`0..3`)**!!
                              - Wait: we can compress **FOUR** short rows (`tail(2b) + r4b(3b) + r4a(4b) + cub_u(5b)`) into **TWO** rows?!
                                Let's check: `3 + 7 + 15 + 18 = 43` (6 bits)!
                                Compress `(tail(2b), r4b(3b), r4a(4b))` -> `S1(4b)` + `C1(4b)` (`3` ANDs!).
                                Wait: we only have `5` free wires! Better yet:
                                - Compress `(tail(2b), r4b(3b), r4a(4b))` -> Row A + Row B (`3` ANDs = `6.00 T`, **eliminates `tail` row completely**!).
                                - Compress `(cub_u(5b), r3b(5b), r3a(6b))` -> Row C + Row D (`5` ANDs? Wait: we only have 5 free wires, and we need 2–3 free wires to run `add_w_mtop`! Can `add_w_mtop` run at `C_fwd = 2` (`NW.fwd` needs ONLY `2` free wires? Wait: `NW.fwd` uses `n-1` ripple carries, freeing each carry as it goes -> `NW.fwd` needs ONLY **2 free wires**!! And `C_rev = 3` (`m_top` gives +1!) -> let's check `add_w_mtop` at `C_fwd = 2, C_rev = 3` vs `C_fwd = 3, C_rev = 4`!!)!).
                                - **EVEN BETTER: DON'T EVEN HOLD `C[0..3]` DURING `add_w_mtop`? Wait — `C` IS the input to Row B, so `C` MUST be held during Row B, UNLESS you free `C` right after Row B!**
                                - Let's benchmark `add_w_mtop(w=7)` at `C_fwd = 2, 3, 4, 5` RIGHT NOW!!
    """
    print("\n=== 2. add_w_mtop(w=7) COST vs C_fwd (for 3:2 CSA compression!) ===", flush=True)
    for C_fwd in (2, 3, 4, 5):
        c = Tape(36); c.tag(f"W7_CF{C_fwd}")
        # Simulate C_fwd free wires AFTER allocating c0 (so C_rev = C_fwd + 1 via m_top!)
        c.reclaim(range(22, 35 - C_fwd))
        L_w = list(range(6)); T_w = list(range(6, 13))
        c0 = c.alloc()[0]; A = L_w + [c0]; m_top = c.bit()
        rf, rr = add_w_mtop(c, A, T_w[:7], T_w[6], m_top, is_last=True, is_first_mtop=True)
        print(f"  w=7 row at C_fwd={C_fwd}, C_rev={C_fwd+1}: fwd={rf:5.2f} rev={rr:5.2f} TOT={rf+rr:5.2f} T", flush=True)


def bench_s2048_w9():
    print("\n=== 3. S_2048_W9 ([f0, f1, L[0..5], c0], w=9) AT C_entry=6 AND C_entry=7 ===", flush=True)
    for C_entry in (6, 7):
        # A) DIV3_from_zero on w=7 [L[0..5], c0] (6+1 -> m_top-ready!)
        c = Tape(36); c.tag(f"DIV3_61_C{C_entry}")
        c.reclaim(range(22, 36 - C_entry))
        L_w = list(range(6)); T_w = list(range(6, 19)); m_top = c.bit()
        i0 = len(c.ops)
        c0 = c.alloc()[0]
        A7 = L_w + [c0]
        debts = {}
        c.cx(A7[0], A7[1])
        prev = c.alloc()[0]; _comp_c(c, None, A7[1], A7[0], prev)
        for i in range(2, 6):
            c.cx(A7[i - 1], A7[i]); c.cx(prev, A7[i])
            nxt = c.alloc()[0]; _comp_c(c, prev, A7[i], A7[i - 1], nxt)
            debts[i - 1] = c.hmr(prev); c.free_([prev]); prev = nxt
        c.cx(A7[5], A7[6]); c.cx(prev, A7[6])
        debts[5] = c.hmr(prev); c.free_([prev])

        def undo_d3(A7=A7, debts=debts, m_top=m_top, c=c):
            c.z(A7[5], m_top)
            cw = {}; cur = None
            for i in range(1, 5):
                wi = c.alloc()[0]; _comp_c(c, cur, A7[i], A7[i - 1], wi); c.z(wi, debts[i]); cw[i + 1] = wi; cur = wi
            _pay_c(c, cw[5], A7[5], A7[4], debts[5])
            _pay_c(c, cw[5], A7[5], A7[4], m_top)
            for i in range(5, 1, -1):
                c.cx(A7[i - 1], A7[i]); c.cx(cw[i], A7[i])
                _erase_c(c, None if i == 2 else cw[i - 1], A7[i - 1], A7[i - 2], cw[i], free=True)
            c.cx(A7[0], A7[1])

        c.install(i0, undo_d3, spares=c.free + [c0])
        f_d3 = c.toffolis_exp(c.ops[i0:]); r_d3 = c.toffolis_exp(c.rev(c.ops[i0:]))

        # B) 5 rows on w=9 [f0, f1, L[0..5], c0]
        c2 = Tape(36); c2.tag(f"S2048_W9_C{C_entry}")
        c2.reclaim(range(22, 36 - C_entry))
        f0, f1, c0b = c2.alloc(3)  # C_entry - 3 free fwd, C_entry - 2 free rev via m_top!
        A9 = [f0, f1] + L_w + [c0b]; m_top2 = c2.bit()
        tf = tr = 0.0
        specs9 = [
            ("r5_3b", T_w[:3], T_w[11]),
            ("r4_5b", T_w[:5], T_w[11]),
            ("r3_7b", T_w[:7], T_w[11]),
            ("r2_9b", T_w[:9], T_w[11]),
            ("r1_9b", T_w[:9], T_w[11]),
        ]
        for idx, (rn, sw, ci) in enumerate(specs9):
            rf, rr = add_w_mtop(c2, A9, sw, ci, m_top2, is_last=(idx == 4), is_first_mtop=(idx == 0))
            tf += rf; tr += rr

        # C) MUL3_2pass on w=9 at C = C_entry - 3 (3 or 4 free!)
        c3 = Tape(36); c3.tag(f"MUL3_W9_C{C_entry}")
        c3.reclaim(range(22, 36 - (C_entry - 3)))
        emit_mul3_2pass(c3, list(range(9)), r0=None, r1=None)
        f_m3 = c3.toffolis_exp(c3.ops); r_m3 = c3.toffolis_exp(c3.rev(c3.ops))
        print(
            f"  C_entry={C_entry}: DIV3_61={f_d3:.2f}+{r_d3:.2f}={f_d3+r_d3:.2f} | "
            f"5-ROWS={tf:.2f}+{tr:.2f}={tf+tr:.2f} | MUL3_w9={f_m3:.2f}+{r_m3:.2f}={f_m3+r_m3:.2f} | "
            f"TOTAL={f_d3+r_d3+tf+tr+f_m3+r_m3:.2f} T!",
            flush=True,
        )


def bench_lift_l6():
    print("\n=== 4. UNSIGNED 5-BIT LIFT ADDER FOR L=6 (T[0..11] += C[0..4], 12 bits) ===", flush=True)
    for label, C_add in [("C_during_add=3", 3), ("C_during_add=4", 4), ("C_during_add=5", 5), ("C_during_add=6", 6)]:
        c = Tape(36); c.tag("LIFT_L6")
        c.reclaim(range(22, 36 - C_add))
        src = [0, 1, 2, 3, 4] + [None] * 7
        tgt = list(range(5, 17))  # 12 bits T[0..11]
        i0 = len(c.ops)
        debts = NW.fwd(c, src, tgt, None)
        def undo_l(src=src, tgt=tgt, debts=debts, Cf=C_add):
            c.flip(tgt)
            NW.game_add(c, src, tgt, None, debts, Cf)
            c.flip(tgt)
        c.install(i0, undo_l)
        f = c.toffolis_exp(c.ops); r = c.toffolis_exp(c.rev(c.ops))
        print(f"  {label:18s}: fwd={f:5.2f} rev={r:5.2f} TOT={f+r:6.2f} T", flush=True)


if __name__ == "__main__":
    bench_direct8_w7()
    bench_direct8_w7_astra()
    bench_s2048_w9()
    bench_lift_l6()
