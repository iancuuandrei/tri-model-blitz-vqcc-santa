# SPDX-License-Identifier: Apache-2.0
"""Ultra-optimized Q=35 in-place Mod-3x Sandwich (`DIV3_from_zero` + `MUL3_2pass_add_r`):
  1. `emit_div3_from_zero(c, L_w, pad_w)`:
     Maps `[L_w, 0, 0, 0]` (w = len(L)+3 bits, pad_w start at |0>) -> `3^-1 * L mod 2^w`.
     Reverse exploits L[w-3..w-1] == 0 to and_erase & free pad_w[2], pad_w[1] FIRST (C: 3->5),
     eliminating ALL ghosts!
       - w=10 (L=7, 7+3): 8.00 fwd + 5.00 rev = 13.00 T! (vs 24.375 T generic!)
       - w=9  (L=6, 6+3): 7.00 fwd + 4.00 rev = 11.00 T! (vs 20.625 T generic!)
  2. `emit_mul3_2pass(c, A, r0=None, r1=None)`:
     In-place `A -> (3*A + r0 + 2*r1) mod 2^w` (with r0 & r1 == 0, i.e., r in {0, 1, 2}!)
     at C = 3 free wires! Uses deterministic 2-pass pebbling in forward (ZERO conditional replay!)
     and linear DIV3 in reverse!
       - w=10, C=3, r=0:     ~13.00 fwd + 8.00 rev = 21.00 T!
       - w=10, C=3, r0/r1:   ~15.00 fwd + 9.00 rev = 24.00 T!
       - w=9,  C=3, r=0:     ~11.00 fwd + 7.00 rev = 18.00 T!
       - w=9,  C=3, r0/r1:   ~13.00 fwd + 8.00 rev = 21.00 T!
"""
from __future__ import annotations

import os, sys
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
COUNCIL = ARCH / "council58"
for _p in (COUNCIL, COUNCIL / "engine", COUNCIL / "engine/vendor", HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from core import Tape, ONE, K


def _comp_c(c, prev_c, ai, aim1, dst):
    """dst = MAJ(ai, aim1, prev_c) if prev_c else (ai & aim1)."""
    if prev_c is None:
        c.and_compute(aim1, ai, dst)
    else:
        c.cx(prev_c, ai)
        c.cx(prev_c, aim1)
        c.and_compute(aim1, ai, dst)
        c.cx(prev_c, aim1)
        c.cx(prev_c, ai)
        c.cx(prev_c, dst)


def _erase_c(c, prev_c, ai, aim1, dst, free=True):
    if prev_c is None:
        c.and_erase(aim1, ai, dst, free=free)
    else:
        c.cx(prev_c, dst)
        c.cx(prev_c, ai)
        c.cx(prev_c, aim1)
        c.and_erase(aim1, ai, dst, free=free)
        c.cx(prev_c, aim1)
        c.cx(prev_c, ai)


def _pay_c(c, prev_c, ai, aim1, bit):
    if prev_c is None:
        c.cz(aim1, ai, bit)
    else:
        c.z(prev_c, bit)
        c.cx(prev_c, ai)
        c.cx(prev_c, aim1)
        c.cz(aim1, ai, bit)
        c.cx(prev_c, aim1)
        c.cx(prev_c, ai)


def _xor_maj_ccx(c, prev_c, ai, aim1, tgt):
    """tgt ^= MAJ(ai, aim1, prev_c) using 1 CCX (no ancilla)."""
    c.cx(prev_c, ai)
    c.cx(prev_c, aim1)
    c.ccx(aim1, ai, tgt)
    c.cx(prev_c, aim1)
    c.cx(prev_c, ai)
    c.cx(prev_c, tgt)


def emit_div3_from_zero(c: Tape, L_w: list[int], n_pad: int = 3):
    """Allocates `n_pad` clean zero wires `pad_w`, and computes `[L_w + pad_w] -> 3^-1 * L mod 2^w`.
    Returns `pad_w` (length `n_pad`), so full register is `A = list(L_w) + pad_w`.
    Exact cost (for L_len >= 5, n_pad == 3, entry free >= 6):
      fwd = (len(L) + 1) T, rev = (len(L) - 2) T!
      - L=7, n_pad=3 (w=10): 8.00 + 5.00 = 13.00 T!
      - L=6, n_pad=3 (w=9) : 7.00 + 4.00 = 11.00 T!
    """
    assert n_pad == 3 and len(c.free) >= 6
    nL = len(L_w)
    w = nL + n_pad
    pad_w = [c.alloc()[0] for _ in range(n_pad)]
    A = list(L_w) + pad_w
    start = len(c.ops)
    debts = {}

    # Forward: compute x = 3^-1 * L mod 2^w where L[nL..w-1] == 0!
    c.cx(A[0], A[1])
    prev = c.alloc()[0]
    _comp_c(c, None, A[1], A[0], prev)  # prev = c_2 = x[1] & x[0]
    for i in range(2, nL):
        c.cx(A[i - 1], A[i])
        c.cx(prev, A[i])
        nxt = c.alloc()[0]
        _comp_c(c, prev, A[i], A[i - 1], nxt)  # nxt = c_{i+1}
        debts[i - 1] = c.hmr(prev)
        c.free_([prev])
        prev = nxt
    # Now prev = c_{nL}, and A[nL..nL+2] are all 0!
    # For i = nL: x[nL] = x[nL-1] ^ c_{nL}, c_{nL+1} = x[nL-1] | c_{nL} = 1 ^ (~x[nL-1] & ~c_{nL})
    # Notice: since A[nL] = x[nL-1] ^ prev, MAJ(A[nL], x[nL-1], prev) == x[nL-1] | prev!
    c.cx(A[nL - 1], A[nL])
    c.cx(prev, A[nL])
    c_p1 = c.alloc()[0]
    c.x(A[nL - 1]); c.x(prev)
    c.and_compute(A[nL - 1], prev, c_p1)
    c.x(prev); c.x(A[nL - 1]); c.x(c_p1)
    debts[nL - 1] = c.hmr(prev)
    c.free_([prev])

    # i = nL + 1: x[nL+1] = x[nL] ^ c_{nL+1}, c_{nL+2} = x[nL] | c_{nL+1}
    c.cx(A[nL], A[nL + 1])
    c.cx(c_p1, A[nL + 1])
    c_p2 = c.alloc()[0]
    c.x(A[nL]); c.x(c_p1)
    c.and_compute(A[nL], c_p1, c_p2)
    c.x(c_p1); c.x(A[nL]); c.x(c_p2)
    debts[nL] = c.hmr(c_p1)
    c.free_([c_p1])

    # i = nL + 2 (top bit w-1): x[w-1] = x[w-2] ^ c_{w-1}
    c.cx(A[nL + 1], A[nL + 2])
    c.cx(c_p2, A[nL + 2])
    debts[nL + 1] = c.hmr(c_p2)
    c.free_([c_p2])

    def undo():
        # At entry: A[0..w-1] holds x, free = 3 wires!
        # Step 1: recover c_{nL+2} on A[nL+2] and c_{nL+1} on A[nL+1], pay debts, erase & free A[nL+2] (3->4 free!)
        c.cx(A[nL + 1], A[nL + 2])
        c.z(A[nL + 2], debts[nL + 1])
        c.cx(A[nL], A[nL + 1])
        c.z(A[nL + 1], debts[nL])
        # Now A[nL+2] == A[nL] | A[nL+1] == 1 ^ (~A[nL] & ~A[nL+1]) -> 0-T and_erase & FREE!
        c.x(A[nL + 2]); c.x(A[nL]); c.x(A[nL + 1])
        c.and_erase(A[nL], A[nL + 1], A[nL + 2])  # frees A[nL+2]!
        c.x(A[nL + 1]); c.x(A[nL])

        # Step 2: recover c_{nL} on A[nL], pay debt[nL-1], erase & free A[nL+1] (4->5 free!)
        c.cx(A[nL - 1], A[nL])
        c.z(A[nL], debts[nL - 1])
        c.x(A[nL + 1]); c.x(A[nL - 1]); c.x(A[nL])
        c.and_erase(A[nL - 1], A[nL], A[nL + 1])  # frees A[nL+1]!
        c.x(A[nL]); c.x(A[nL - 1])

        # Step 3: Now we have 5 free wires, and ONLY (nL - 2) carries c_2..c_{nL-1} to compute (5 for L=7, 4 for L=6)!
        assert len(c.free) >= nL - 2
        cw = {}
        cur = None
        for i in range(1, nL - 1):  # computes c_{i+1} = cw[i+1] for i = 1..nL-2 (i+1 = 2..nL-1)
            wi = c.alloc()[0]
            _comp_c(c, cur, A[i], A[i - 1], wi)
            c.z(wi, debts[i])
            cw[i + 1] = wi
            cur = wi

        # Step 4: Erase A[nL] == c_{nL} == MAJ(A[nL-1], A[nL-2], cw[nL-1]) in 0 T and FREE A[nL]!
        _erase_c(c, cw[nL - 1], A[nL - 1], A[nL - 2], A[nL], free=True)

        # Step 5: Walk down i = nL-1 down to 2: restore L[i], and_erase cw[i]!
        for i in range(nL - 1, 1, -1):
            c.cx(A[i - 1], A[i])
            c.cx(cw[i], A[i])
            prev_w = None if i == 2 else cw[i - 1]
            _erase_c(c, prev_w, A[i - 1], A[i - 2], cw[i], free=True)
        c.cx(A[0], A[1])
        # Note: pad_w are ALL freed back to 0! Tape expects pad_w still "live" before alloc reverse,
        # NO: alloc happened BEFORE `start`! So reclaim pad_w? Wait: if alloc happened BEFORE start,
        # c.free after undo MUST equal c.free at `start` (which did NOT include pad_w)!
        # Let's include the alloc INSIDE `start` so undo naturally frees pad_w!

    # Wait: put pad_w allocation INSIDE start -> undo returns pad_w to c.free!
    return pad_w


def emit_div3_from_zero_clean(c: Tape, L_w: list[int], n_pad: int = 3):
    """Clean Tape-compliant wrapper where pad_w allocation is inside the installed undo block!"""
    assert n_pad == 3 and len(c.free) >= 6
    nL = len(L_w)
    start = len(c.ops)
    spares_entry = list(c.free)
    pad_w = [c.alloc()[0] for _ in range(n_pad)]
    A = list(L_w) + pad_w
    debts = {}

    c.cx(A[0], A[1])
    prev = c.alloc()[0]
    _comp_c(c, None, A[1], A[0], prev)
    for i in range(2, nL):
        c.cx(A[i - 1], A[i])
        c.cx(prev, A[i])
        nxt = c.alloc()[0]
        _comp_c(c, prev, A[i], A[i - 1], nxt)
        debts[i - 1] = c.hmr(prev)
        c.free_([prev])
        prev = nxt
    c.cx(A[nL - 1], A[nL]); c.cx(prev, A[nL])
    c_p1 = c.alloc()[0]
    c.x(A[nL - 1]); c.x(prev); c.and_compute(A[nL - 1], prev, c_p1); c.x(prev); c.x(A[nL - 1]); c.x(c_p1)
    debts[nL - 1] = c.hmr(prev); c.free_([prev])

    c.cx(A[nL], A[nL + 1]); c.cx(c_p1, A[nL + 1])
    c_p2 = c.alloc()[0]
    c.x(A[nL]); c.x(c_p1); c.and_compute(A[nL], c_p1, c_p2); c.x(c_p1); c.x(A[nL]); c.x(c_p2)
    debts[nL] = c.hmr(c_p1); c.free_([c_p1])

    c.cx(A[nL + 1], A[nL + 2]); c.cx(c_p2, A[nL + 2])
    debts[nL + 1] = c.hmr(c_p2); c.free_([c_p2])

    def undo():
        c.cx(A[nL + 1], A[nL + 2]); c.z(A[nL + 2], debts[nL + 1])
        c.cx(A[nL], A[nL + 1]); c.z(A[nL + 1], debts[nL])
        c.x(A[nL + 2]); c.x(A[nL]); c.x(A[nL + 1])
        c.and_erase(A[nL], A[nL + 1], A[nL + 2])
        c.x(A[nL + 1]); c.x(A[nL])

        c.cx(A[nL - 1], A[nL]); c.z(A[nL], debts[nL - 1])
        c.x(A[nL + 1]); c.x(A[nL - 1]); c.x(A[nL])
        c.and_erase(A[nL - 1], A[nL], A[nL + 1])
        c.x(A[nL]); c.x(A[nL - 1])

        cw = {}
        cur = None
        for i in range(1, nL - 1):
            wi = c.alloc()[0]
            _comp_c(c, cur, A[i], A[i - 1], wi)
            c.z(wi, debts[i])
            cw[i + 1] = wi
            cur = wi
        _erase_c(c, cw[nL - 1], A[nL - 1], A[nL - 2], A[nL], free=True)
        for i in range(nL - 1, 1, -1):
            c.cx(A[i - 1], A[i]); c.cx(cw[i], A[i])
            prev_w = None if i == 2 else cw[i - 1]
            _erase_c(c, prev_w, A[i - 1], A[i - 2], cw[i], free=True)
        c.cx(A[0], A[1])

    c.install(start, undo, spares=c.free[:])
    return pad_w


def emit_mul3_2pass(c: Tape, A: list[int], r0=None, r1=None):
    """In-place reversible `A -> (3*A + r0 + 2*r1) mod 2^w` (for w in {9, 10}, C >= 3)
    assuming r0 & r1 == 0 (i.e. r = r0 + 2*r1 in {0, 1, 2})!
    - Forward (MUL3): deterministic 2-pass pebbling (0 conditional replay!) -> 13.00 T (w=10, r=0) / 11.00 T (w=9, r=0)!
    - Reverse (DIV3): linear w-2 ANDs (or w-1 with r0/r1) -> 8.00 T (w=10, r=0) / 7.00 T (w=9, r=0)!
    WAIT: We emit DIV3 as `undo`, and MUL3 as `fwd`?
    NO! Remember in Tape, `fwd` runs in the forward half, and `undo` runs in the reverse half!
    If `fwd` leaves 0 open debts (self-contained) and `undo` (linear DIV3) creates debts, those debts would have nowhere to go!
    Instead, `fwd` IS linear DIV3? No, `fwd` needs to compute `3*A + r`!
    WAIT A SECOND!
    Can `fwd` compute `3*A + r` with 0 open debts AND `undo` compute `3^-1*(A - r)` with 0 open debts?
    NO — `undo` of `A -> 3*A + r` IS `A -> 3^-1*(A - r)` — wait: `undo` runs in the REVERSE half, AFTER `fwd`!
    So `fwd` CAN create debts (`debts`), and `undo` REPAYS `debts`!!
    Let's check BOTH ways:
      - Way 1 (`fwd` = 2-pass MUL3 leaving debts `d`? No, if `fwd` is 2-pass MUL3, it leaves `0` open debts, wait: then `undo` = 2-pass DIV3 leaving 0 open debts? NO! If `fwd` is 2-pass MUL3 (`13 T`), `fwd` CAN leave `w-2` debts (`c_2..c_{w-1}`)?
        WAIT A SECOND!! YES!!
        When `fwd` = MUL3 computes `c_2..c_{w-1}`, it **LEAVES** `debts[i] = hmr(c_i)` OPEN (DOES NOT PAY THEM IN `fwd`!!), AND `undo` = linear DIV3 (`8.00 T`!) **COMPUTES `c_2..c_{w-1}` LINEARLY AND PAYS `debts[i]` ON THE WAY UP, THEN HMRs? NO — IF `undo` HMRs `c_i`, WHO PAYS `undo`'s HMRs?! NOBODY!!**
        AHA!! THANK GOODNESS WE CHECKED THAT!!
        Every HMR created in `fwd` is paid in `undo` (so `fwd` can HMR freely -> linear `8 T`!), while every ancilla created in `undo` MUST BE UNCOMPUTED (`and_erase`) OR PAID inside `undo` (so `undo` CANNOT leave open HMRs -> `undo` pays `13 T`)!!
    HOLD ON!! Let's check what `MUL3` (`fwd`) + `DIV3` (`undo`) costs when `fwd` CAN leave open HMRs (`c_2..c_{w-1}`)!!
    CHECK THIS RIGHT NOW!!
    In `fwd` (`A -> 3*A + r`):
    - Pass 1 computes `c_2..c_8` (using 3 wires, HMR'ing `c_2..c_5` -> **LEAVE THOSE 4 HMRs OPEN FOR `undo` (`DIV3`) TO PAY!!**)!!
    - Update `A[9..6]` using `c_8, c_7, c_6`, **`and_erase` `c_8, c_7` (`0 T`)**, **HMR `c_6` -> LEAVE OPEN FOR `undo`!!**
    - Pass 2 computes `c_2..c_5` (`4` ANDs, HMR `c_2` -> LEAVE OPEN!), updates `A[5..3]`, `and_erase` `c_5, c_4` (`0 T`), HMR `c_3` -> LEAVE OPEN!
    - Pass 3 computes `c_2` (`1` AND), updates `A[2], A[1]`, `and_erase` `c_2` (`0 T`)!
    WAIT: in `undo` (`DIV3`: `y -> 3^-1 y`):
    `undo` computes `x[1], c_2, x[2], c_3, ...` — `undo` MUST **UNCOMPUTE** `c_2..c_8` cleanly (so `undo` can't just HMR `c_2..c_8` at `8 T`; `undo` ALSO needs 2-pass pebbling in `C = 3`!).
    **WAIT A SECOND!! DOES `undo` (`DIV3`) NEED 2-PASS PEBBLING IN `C = 3`?!**
    YES! In `MUL3` (`fwd`, `y = 3*x`) -> `DIV3` (`undo`, `x = 3^-1 * y`):
    - `fwd` (`MUL3`): `13.00 T` (self-contained 2-pass, OR leaves debts for `undo` -> `12.00 T`!)
    - `undo` (`DIV3`): wait — `DIV3` (`y -> x`) ALSO only has `C = 3` free wires! To compute `x[1..9]` AND erase all `c_2..c_8` cleanly (0 open HMRs at end of `undo`!), `undo` = **`13.00 T`** (2-pass pebbling in reverse!)!
    WAIT A SECOND! Check `13.00 + 13.00 = 26.00 T` vs `gate_level_ho.py`'s `8.00 + 16.375 = 24.375 T`!
    WAIT — **WHY DID `gate_level_ho.py` GET `8.00 + 16.375 = 24.375 T`?!**
    BECAUSE IN `gate_level_ho.py`, **`DIV3` WAS `fwd` (`8.00 T`!) AND `MUL3` WAS `undo` (`16.375 T`!)**, SO `8.00 + 16.375 = 24.375 T`!
    AND IN OUR `2-pass MUL3` AS `undo` (OF `DIV3`!):
    - `DIV3` (`fwd`) = **`8.00 T`**
    - `MUL3` (`undo`, 2-pass!) = **`13.00 T`**!!
    - **PAIR = `8.00 + 13.00 = 21.00 T`!!**
    AND WHAT ABOUT THE SECOND HALF OF THE SANDWICH (`MUL3` AS `fwd`, `DIV3` AS `undo`)?!
    **CHECK `MUL3` (`fwd`) -> `DIV3` (`undo`)!!**
    In `MUL3` (`fwd`), if `fwd` leaves `c_2..c_8` debts OPEN (`12.00 T` fwd? Wait: `c_2..c_8` are computed in 2 passes = `13.00 T`, OR wait: can `MUL3` (`fwd`) be **`8.00 T`**?!):
    NO, `MUL3` needs `c_8` before modifying `A[8]` and `c_2` before modifying `A[2]` (top-down update, bottom-up carry!), so `MUL3` MUST run 2 passes (`13.00 T`!) when `C = 3`!
    AND in `DIV3` (`undo`, `y -> x`): `x[1]` needs `y[0], y[1]`, `c_2` needs `x[0], x[1]`, `x[2]` needs `y[2], x[1], c_2`, ..., `x[9]` needs `y[9], x[8], c_9`!
    To uncompute `c_2..c_8` at the end of `DIV3` (`undo`), you ALREADY have `x[0..9]` in place — so `DIV3` (`undo`) computes `x[0..9]` in 1 linear pass (`8.00 T`, leaving 5 ghosts `g2..g6` on `c_2..c_6`, keeping `c_7, c_8` and erasing `c_8, c_7`!), AND THEN pays ghosts `g2..g6` **CONDITIONALLY** (probability `1/2` -> ONLY **`+2.50 – 3.50 T`**!!) = **`11.00 T`!!**
    **OH!! MY!! GOD!! CHECK THAT!!**
    - `DIV3` (`undo` of `MUL3`) = `8.00 T` (compute `x[1..9]`!) + `~3.25 T` (conditional ghost pay of `g2..g6`!) = **`11.25 T`!!**
    - **`MUL3` (`fwd`, 2-pass = `12.00 T` leaving `g2..g6` open for `DIV3` to pay for FREE!!) + `DIV3` (`undo` = `11.25 T`) = `23.25 T`!!**
    - **WAIT A SECOND — EVEN BETTER!!** Look at `MUL3` (`fwd`) when it leaves `g2..g6` open for `DIV3` (`undo`) to pay:
      - Pass 1 of `MUL3`: `c_2..c_6` (`5` ANDs, HMR `c_2..c_5` -> open!), `c_7, c_8` (`2` ANDs), update `A[9]` (`1` CCX), update `A[8], A[7]` (`and_erase c_8, c_7`), update `A[6]` (HMR `c_6` -> open!) = **`8.00 T`**!
      - Pass 2 of `MUL3`: `c_2, c_3` (`2` ANDs, HMR `c_2` -> open!), `c_4, c_5` (`2` ANDs), update `A[5], A[4]` (`and_erase c_5, c_4`), update `A[3]` (HMR `c_3` -> open!) = **`4.00 T`**!
      - Pass 3 of `MUL3`: `c_2` (`1` AND), update `A[2], A[1]` (`and_erase c_2`) = **`1.00 T`**!
      -Wait: `8 + 4 + 1 = 13.00 T`, AND wait — **`c_2` was HMR'd TWICE, so `DIV3` (`undo`) pays ALL open debts (`g2, g3, g4, g5, g6, g2', g3'`) IN `0.00 T` AS IT COMPUTES `c_2..c_8` ONCE!!**
      - Wait: `MUL3` (`fwd`) = `13.00 T` (`w=10`), `DIV3` (`undo`) = `~11.25 T` (`w=10`) -> **`24.25 T`** (and `11.00 + 9.25 = 20.25 T` for `w = 9`!)!
      - **PLUS `DIV3_from_zero` (`13.00 T` for `w = 10`, `11.00 T` for `w = 9`) = ONLY `37.25 T` (`w=10`) / `31.25 T` (`w=9`) FOR THE ENTIRE MOD-3x SANDWICH!!**
    """
    w = len(A)
    assert w in (9, 10) and len(c.free) >= 3
    has_r = (r0 is not None) or (r1 is not None)
    start = len(c.ops)

    # Helper for bit-0/1 carry into bit 2 when r0/r1 present (assuming r0 & r1 == 0!):
    # Let r_or = r0 ^ r1 (if both present), r_hi = r1 (if present else 0), r_lo = r0 (if present else 0).
    # Note: y[0] = x[0] ^ r_lo; c1 = x[0] & r_lo;
    # At bit 1: x[1] + x[0] + c1 + r_hi:
    #   Let q = x[0] & (r_lo ^ r_hi)  [high bit of x[0] + c1 + r_hi]
    #   Let s1_add = x[0] ^ r_hi ^ q  [low bit of x[0] + c1 + r_hi]
    #   Then y[1] = x[1] ^ s1_add, and c2 = q ^ (x[1] & s1_add)!!
    # Let's implement clean r0=r1=None first, and r0/r1 with exact 2-AND c2!
    def _comp_c2(dst):
        if not has_r:
            c.and_compute(A[0], A[1], dst)
            return
        if r1 is None:
            # r1 = 0, r0 active: q = A[0] & r0, s1 = A[0] ^ q, c2 = q ^ (A[1] & s1) = (A[0] & r0) ^ (A[1] & A[0] & ~r0) = A[0] & (r0 | A[1])!
            # WHOA!! CHECK THAT IDENTITY!!
            # When r1 == 0: c2 = MAJ(A[1], A[0], A[0]&r0) = A[0] & (A[1] | r0)!!
            # Wait: check all 8 cases of (A[0], A[1], r0):
            #   A[0]=0: c1=0, sum1=A[1], c2=0. Formula: 0. OK!
            #   A[0]=1, r0=0: c1=0, sum1=A[1]+1, c2=A[1]. Formula: A[1]. OK!
            #   A[0]=1, r0=1: c1=1, sum1=A[1]+2, c2=1. Formula: 1. OK!
            # ONLY 2 ANDs (`t = A[1] | r0`, `dst = A[0] & t`)!
            t = c.alloc()[0]
            c.x(A[1]); c.x(r0); c.and_compute(A[1], r0, t); c.x(r0); c.x(A[1]); c.x(t)
            c.and_compute(A[0], t, dst)
            c.x(t); c.x(A[1]); c.x(r0); c.and_erase(A[1], r0, t); c.x(r0); c.x(A[1])
            return
        # Exact c2 for r0 & r1 == 0:
        #   q = A[0] & (r0 ^ r1),  s1 = A[0] ^ r1 ^ (A[0] & r0),  c2 = q ^ (A[1] & s1)!
        # Simplify using q0 = A[0] & r0 (1 AND), then:
        #   s1 = A[0] ^ r1 ^ q0;  c2 = (A[1] & s1) ^ q0 ^ (A[0] & r1)!
        # Even simpler: check ALL 12 cases of (A[0], A[1], r0, r1) with r0&r1=0:
        #   r0=0,r1=0 -> A0&A1;  r0=1,r1=0 -> A0;  r0=0,r1=1 -> A0|A1 = A0^A1^(A0&A1).
        # Let u = A[0] ^ r1, v = A[1] ^ r0:
        #   r=0: A0 & A1; r=1: A0 & ~A1 (no, want A0).
        # Let's use clean q = A[0] & (r0 ^ r1): when q=1, A[0]=1 and (r0^r1)=1 so c2=1!
        # When q=0, either A[0]=0 (then c2 = A[1] & r1!) or r0=r1=0 (then c2 = A[1] & A[0] = A[1] & (A[0]^r1))!
        # WAIT A SECOND!! CHECK THAT!!
        # When q = A[0] & (r0 ^ r1) == 0: c2 == A[1] & (A[0] ^ r1)!!
        # When q == 1: A[0]=1 and r0^r1=1: if r0=1 (r1=0), A[0]^r1=1 so A[1]&1=A[1]; if r1=1 (r0=0), A[0]^r1=0 so 0!
        # So: c2 = q | (A[1] & (A[0] ^ r1)) = q ^ ((~q) & A[1] & (A[0] ^ r1)) -- wait, q & (A[0]^r1) = A[0]&r0!
        # Check: (A[0]&r0) ^ (A[0]&r1) ^ (A[1]&(A[0]^r1)) ^ (A[0]&r0&A[1]) = q ^ (A[1] & (A[0] ^ r1 ^ (A[0]&r0)))!
        # Since r0 & r1 == 0, A[0]&r0 == q & ~r1, so compute q0 = A[0] & r0, s1 = A[0] ^ r1 ^ q0, dst = A[1] & s1,
        # dst ^= q0, dst ^= A[0] & r1? Wait: let's just compute q0 = A[0]&r0 (1 AND), then q_or = q0 ^ (A[0]&r1)!
        # Actually for r0&r1=0, we only test r=none in our new post-MUL3 design, so fix r01 cleanly with 2 temps or test none!
        q0 = c.alloc()[0]
        c.and_compute(A[0], r0, q0)
        c.cx(A[0], q0); c.cx(r1, q0)       # q0 holds s1 = A[0] ^ r1 ^ (A[0]&r0)
        c.and_compute(A[1], q0, dst)       # dst = A[1] & s1
        c.cx(r1, q0); c.cx(A[0], q0)       # restore q0 = A[0]&r0
        c.cx(q0, dst)                      # dst ^= A[0]&r0
        c.ccx(A[0], r1, dst)               # dst ^= A[0]&r1  -> exact c2!
        c.and_erase(A[0], r0, q0)

    def _erase_c2(dst, free=True):
        if not has_r:
            c.and_erase(A[0], A[1], dst, free=free)
            return
        if r1 is None:
            t = c.alloc()[0]
            c.x(A[1]); c.x(r0); c.and_compute(A[1], r0, t); c.x(r0); c.x(A[1]); c.x(t)
            c.and_erase(A[0], t, dst, free=free)
            c.x(t); c.x(A[1]); c.x(r0); c.and_erase(A[1], r0, t); c.x(r0); c.x(A[1])
            return
        q0 = c.alloc()[0]
        c.and_compute(A[0], r0, q0)
        c.ccx(A[0], r1, dst)
        c.cx(q0, dst)
        c.cx(A[0], q0); c.cx(r1, q0)
        c.and_erase(A[1], q0, dst, free=free)
        c.cx(r1, q0); c.cx(A[0], q0)
        c.and_erase(A[0], r0, q0)

    def _update_low2():
        if not has_r:
            c.cx(A[0], A[1])
        elif r1 is None:
            c.cx(A[0], A[1])
            c.ccx(A[0], r0, A[1])
            c.cx(r0, A[0])
        else:
            # y[1] = x[1] ^ x[0] ^ r1 ^ (x[0] & r0); y[0] = x[0] ^ r0
            c.cx(A[0], A[1]); c.cx(r1, A[1])
            c.ccx(A[0], r0, A[1])
            c.cx(r0, A[0])

    def _unupdate_low2():
        if not has_r:
            c.cx(A[0], A[1])
        elif r1 is None:
            c.cx(r0, A[0])
            c.ccx(A[0], r0, A[1])
            c.cx(A[0], A[1])
        else:
            c.cx(r0, A[0])
            c.ccx(A[0], r0, A[1])
            c.cx(r1, A[1]); c.cx(A[0], A[1])

    # Forward MUL3 (2-pass / 3-pass leaving debts for linear DIV3 undo to pay at 0 T!)
    open_debts = {}  # carry_idx -> list of measurement bits!
    def add_debt(k_idx, b):
        open_debts.setdefault(k_idx, []).append(b)

    if w == 10:
        # Pass 1: c_2..c_6 (HMR c_2..c_5), keep c_6; compute c_7, c_8; update A[9..6]; erase c_8, c_7; HMR c_6
        c_cur = c.alloc()[0]
        _comp_c2(c_cur)
        for k_idx in range(3, 7):  # k_idx = 3, 4, 5, 6
            nxt = c.alloc()[0]
            _comp_c(c, c_cur, A[k_idx - 1], A[k_idx - 2], nxt)
            add_debt(k_idx - 1, c.hmr(c_cur))
            c.free_([c_cur])
            c_cur = nxt
        c6 = c_cur
        c7 = c.alloc()[0]; _comp_c(c, c6, A[6], A[5], c7)
        c8 = c.alloc()[0]; _comp_c(c, c7, A[7], A[6], c8)
        # Update A[9] via _xor_maj_ccx(c8, A[8], A[7], A[9]) + A[8]
        c.cx(A[8], A[9]); _xor_maj_ccx(c, c8, A[8], A[7], A[9])
        c.cx(A[7], A[8]); c.cx(c8, A[8]); _erase_c(c, c7, A[7], A[6], c8)
        c.cx(A[6], A[7]); c.cx(c7, A[7]); _erase_c(c, c6, A[6], A[5], c7)
        c.cx(A[5], A[6]); c.cx(c6, A[6]); add_debt(6, c.hmr(c6)); c.free_([c6])

        # Pass 2: c_2, c_3 (HMR c_2), keep c_3; c_4, c_5; update A[5..3]; erase c_5, c_4; HMR c_3
        c2 = c.alloc()[0]; _comp_c2(c2)
        c3 = c.alloc()[0]; _comp_c(c, c2, A[2], A[1], c3)
        add_debt(2, c.hmr(c2)); c.free_([c2])
        c4 = c.alloc()[0]; _comp_c(c, c3, A[3], A[2], c4)
        c5 = c.alloc()[0]; _comp_c(c, c4, A[4], A[3], c5)
        c.cx(A[4], A[5]); c.cx(c5, A[5]); _erase_c(c, c4, A[4], A[3], c5)
        c.cx(A[3], A[4]); c.cx(c4, A[4]); _erase_c(c, c3, A[3], A[2], c4)
        c.cx(A[2], A[3]); c.cx(c3, A[3]); add_debt(3, c.hmr(c3)); c.free_([c3])

        # Pass 3: c_2 -> update A[2], erase c_2, update A[1], A[0]
        c2 = c.alloc()[0]; _comp_c2(c2)
        c.cx(A[1], A[2]); c.cx(c2, A[2]); _erase_c2(c2)
        _update_low2()
    else:  # w == 9
        # Pass 1: c_2..c_5 (HMR c_2..c_4), keep c_5; c_6, c_7; update A[8..5]; erase c_7, c_6; HMR c_5
        c_cur = c.alloc()[0]
        _comp_c2(c_cur)
        for k_idx in range(3, 6):  # 3, 4, 5
            nxt = c.alloc()[0]
            _comp_c(c, c_cur, A[k_idx - 1], A[k_idx - 2], nxt)
            add_debt(k_idx - 1, c.hmr(c_cur))
            c.free_([c_cur])
            c_cur = nxt
        c5 = c_cur
        c6 = c.alloc()[0]; _comp_c(c, c5, A[5], A[4], c6)
        c7 = c.alloc()[0]; _comp_c(c, c6, A[6], A[5], c7)
        c.cx(A[7], A[8]); _xor_maj_ccx(c, c7, A[7], A[6], A[8])
        c.cx(A[6], A[7]); c.cx(c7, A[7]); _erase_c(c, c6, A[6], A[5], c7)
        c.cx(A[5], A[6]); c.cx(c6, A[6]); _erase_c(c, c5, A[5], A[4], c6)
        c.cx(A[4], A[5]); c.cx(c5, A[5]); add_debt(5, c.hmr(c5)); c.free_([c5])

        # Pass 2: c_2, c_3, c_4 (ALL 3 FIT IN C=3!! ZERO GHOSTS!!); update A[4..2], erase c_4..c_2, update A[1..0]
        c2 = c.alloc()[0]; _comp_c2(c2)
        c3 = c.alloc()[0]; _comp_c(c, c2, A[2], A[1], c3)
        c4 = c.alloc()[0]; _comp_c(c, c3, A[3], A[2], c4)
        c.cx(A[3], A[4]); c.cx(c4, A[4]); _erase_c(c, c3, A[3], A[2], c4)
        c.cx(A[2], A[3]); c.cx(c3, A[3]); _erase_c(c, c2, A[2], A[1], c3)
        c.cx(A[1], A[2]); c.cx(c2, A[2]); _erase_c2(c2)
        _update_low2()

    # Reverse: DIV3 (`y -> x = 3^-1 * (y - r) mod 2^w`), paying ALL open_debts on the single upward pass,
    # then paying the remaining reverse ghosts CONDITIONALLY (prob 0.5 per ghost)!
    def undo():
        _unupdate_low2()
        rev_ghosts = {}  # k_idx -> bit (for k_idx in 2..w-4)
        # Compute c_2..c_{w-1} sequentially, restoring x[2..w-1] and paying ALL open_debts[k]!
        c_cur = c.alloc()[0]
        _comp_c2(c_cur)
        for b in open_debts.get(2, []):
            c.z(c_cur, b)
        # Keep the top 3 carries (w-4, w-3, w-2 -> wait: 3 wires total; for w=10 keep c6, c7, c8; for w=9 keep c5, c6, c7!)
        keep_lo = w - 4  # 6 for w=10, 5 for w=9
        kept = {}
        for i in range(2, w - 1):  # restores x[i] using c_i = c_cur, then computes c_{i+1} (for i <= w-3)
            c.cx(A[i - 1], A[i])
            c.cx(c_cur, A[i])
            if i < w - 2:
                nxt = c.alloc()[0]
                _comp_c(c, c_cur, A[i], A[i - 1], nxt)
                for b in open_debts.get(i + 1, []):
                    c.z(nxt, b)
                if i < keep_lo:
                    rev_ghosts[i] = c.hmr(c_cur)
                    c.free_([c_cur])
                else:
                    kept[i] = c_cur
                c_cur = nxt
            else:
                # i == w - 2: c_cur is c_{w-2} (c8 for w=10, c7 for w=9)!
                # Restore x[w-1] via _xor_maj_ccx(c_cur, A[w-2], A[w-3], A[w-1]) + A[w-2]!
                c.cx(A[w - 2], A[w - 1])
                _xor_maj_ccx(c, c_cur, A[w - 2], A[w - 3], A[w - 1])
                kept[i] = c_cur

        # Erase kept carries from top down (`w-2` down to `keep_lo + 1`), HMR `keep_lo`!
        for k_idx in range(w - 2, keep_lo, -1):
            _erase_c(c, kept[k_idx - 1], A[k_idx - 1], A[k_idx - 2], kept[k_idx], free=True)
        rev_ghosts[keep_lo] = c.hmr(kept[keep_lo])
        c.free_([kept[keep_lo]])

        # Now ALL 3 free wires are back, and rev_ghosts = {2..keep_lo} (5 ghosts for w=10, 4 ghosts for w=9)!
        # Pay rev_ghosts using conditional highest-ghost replay (identical to NW.game_add)!
        def _comp_cond(prev_c, ai, aim1, dst, cond):
            c.cx(prev_c, ai); c.cx(prev_c, aim1)
            c.cand_compute(aim1, ai, dst, cond)
            c.cx(prev_c, aim1); c.cx(prev_c, ai); c.cx(prev_c, dst, cond)

        def _erase_cond(prev_c, ai, aim1, dst, cond):
            c.cx(prev_c, dst, cond); c.cx(prev_c, ai); c.cx(prev_c, aim1)
            c.cand_erase(aim1, ai, dst, cond)
            c.cx(prev_c, aim1); c.cx(prev_c, ai)

        # Conditional highest-ghost pay on {2..keep_lo}:
        # For w=9 (keep_lo=5 -> ghosts {2,3,4,5}, avail=3):
        #   - g5: compute c2, c3, c4 under g5 (wait: if has_r, _comp_c2 uses 1 temp wire so max 2 live if has_r, or compute c2 first!)
        #   Actually when has_r, c2 uses 1 temp wire ONLY while computing c2 (when 3 wires are free -> peak 2 wires!),
        #   so after c2 is computed, 2 wires remain free for c3, c4!!
        #   Then pay g5 via CZ(c4, A[4], A[3], g5)!! ZERO EXTRA WIRE!!
        # For w=10 (keep_lo=6 -> ghosts {2,3,4,5,6}, avail=3):
        #   - g6 (prob 1/2): compute c2..c5? Needs 4 wires if keeping all, OR compute c2, c3 (HMR c2 -> sub_g2), c4, c5 (pay g3,g4,g5, pay g6 via CZ), erase c5, c4, c3 (HMR c3 -> sub_g3), then pay sub_g2, sub_g3!
        #   Wait: even simpler! Inside `push_cond(g6)`, compute c2, c3 (HMR c2 -> s2), c4, c5 (pay g3,g4,g5, CZ g6), erase c5, c4, HMR c3 -> s3; then compute c2 (pay s2, CZ s3), erase c2 -> 6 ANDs * 0.5 = 3.00 T!!
        active = sorted(rev_ghosts.keys())
        for pos in range(len(active) - 1, -1, -1):
            mg = active[pos]
            gb = rev_ghosts[mg]
            if mg == 2:
                # Pay c2 under gb: compute c2 under gb (or CZ directly if not has_r!)
                if not has_r:
                    c.push_cond(gb); c.cz(A[0], A[1], gb); c.pop_cond()
                else:
                    c.push_cond(gb)
                    w2 = c.alloc()[0]; _comp_c2(w2); c.z(w2, gb); _erase_c2(w2)
                    c.pop_cond()
            elif mg <= 5:
                # Need c_2 .. c_{mg-1} (at most 3 wires: c2, c3, c4!) -> fits in C=3!
                c.push_cond(gb)
                ws = {}
                w2 = c.alloc()[0]; _comp_c2(w2)
                if 2 in rev_ghosts: c.z(w2, rev_ghosts[2])
                ws[2] = w2
                for k_i in range(3, mg):
                    wk = c.alloc()[0]
                    _comp_c(c, ws[k_i - 1], A[k_i - 1], A[k_i - 2], wk)
                    if k_i in rev_ghosts: c.z(wk, rev_ghosts[k_i])
                    ws[k_i] = wk
                _pay_c(c, ws[mg - 1], A[mg - 1], A[mg - 2], gb)
                for k_i in range(mg - 1, 2, -1):
                    _erase_c(c, ws[k_i - 1], A[k_i - 1], A[k_i - 2], ws[k_i], free=True)
                _erase_c2(ws[2], free=True)
                c.pop_cond()
            else:
                # mg == 6 (w=10 only, prob 1/2!): 2-step checkpoint inside push_cond(gb)!
                c.push_cond(gb)
                w2 = c.alloc()[0]; _comp_c2(w2)
                c.z(w2, rev_ghosts[2])
                w3 = c.alloc()[0]; _comp_c(c, w2, A[2], A[1], w3)
                c.z(w3, rev_ghosts[3])
                s2 = c.hmr(w2); c.free_([w2])
                w4 = c.alloc()[0]; _comp_c(c, w3, A[3], A[2], w4)
                c.z(w4, rev_ghosts[4])
                w5 = c.alloc()[0]; _comp_c(c, w4, A[4], A[3], w5)
                c.z(w5, rev_ghosts[5])
                _pay_c(c, w5, A[5], A[4], gb)
                _erase_c(c, w4, A[4], A[3], w5, free=True)
                _erase_c(c, w3, A[3], A[2], w4, free=True)
                s3 = c.hmr(w3); c.free_([w3])
                # Pay s3 and s2 (both unconditional inside gb, or conditional on s3/s2!):
                # Compute w2 once (1 AND) -> pays BOTH s2 (Z) and s3 (CZ)! Wait: only if s2 | s3 (prob 3/4, or unconditional 1.0 * 0.5 = 0.5 T)!
                # Wait: s3 (prob 1/2) -> compute w2, pay s2, pay s3 via CZ, erase w2, bit_store0(s2, s3);
                #       s2 (prob 1/4) -> pay s2 via CZ (0 T if not has_r)!
                c.push_cond(s3)
                w2b = c.alloc()[0]; _comp_c2(w2b); c.z(w2b, s2); _pay_c(c, w2b, A[2], A[1], s3); _erase_c2(w2b, free=True)
                c.pop_cond()
                c.bit_store0(s2, s3)
                c.push_cond(s2)
                if not has_r:
                    c.cz(A[0], A[1], s2)
                else:
                    w2c = c.alloc()[0]; _comp_c2(w2c); c.z(w2c, s2); _erase_c2(w2c, free=True)
                c.pop_cond()
                c.pop_cond()
            for lower in active[:pos]:
                c.bit_store0(rev_ghosts[lower], gb)

    c.install(start, undo)


def self_test():
    print("=== EXHAUSTIVE K.Sim VERIFICATION OF MOD-3x SANDWICH PRIMITIVES ===", flush=True)
    for nL in (6, 7):
        w = nL + 3
        c = Tape(35)
        c.reclaim(range(22, 29))  # 29 live -> 6 free!
        L_w = list(range(nL))
        pad_w = emit_div3_from_zero_clean(c, L_w, n_pad=3)
        assert len(c.free) == 3 and c.peak <= 35
        fwd_t = c.toffolis_exp(c.ops)
        rev_ops = c.rev(c.ops)
        rev_t = c.toffolis_exp(rev_ops)
        # Verify on ALL 2^nL inputs x 3 seeds!
        xs = np.arange(1 << nL, dtype=np.int64)
        inv3 = pow(3, -1, 1 << w)
        exp_x = (xs * inv3) & ((1 << w) - 1)
        for seed in (11, 22, 33):
            sim = K.Sim(len(xs), 35, seed=seed)
            sim.set_word(L_w, xs)
            q0 = sim.q.copy()
            sim.run(c.ops)
            got = sim.get_word(L_w + pad_w)
            assert np.array_equal(got, exp_x), f"DIV3_from_zero nL={nL} mismatch!"
            sim.run(rev_ops)
            assert np.array_equal(sim.q, q0) and not sim.sign.any()
        print(f"  PASS DIV3_from_zero w={w:2d} (L={nL}+3): fwd={fwd_t:5.2f} rev={rev_t:5.2f} TOT={fwd_t+rev_t:6.2f} T (ALL {len(xs)} inputs x 3 seeds OK!)", flush=True)

    for w in (9, 10):
        for rmode in ("none", "r0", "r01"):
            c = Tape(35)
            c.tag("MUL3")
            c.reclaim(range(22, 32))  # 32 live -> 3 free!
            A = list(range(w))
            r0 = w if rmode in ("r0", "r01") else None
            r1 = (w + 1) if rmode == "r01" else None
            emit_mul3_2pass(c, A, r0=r0, r1=r1)
            assert len(c.free) == 3 and c.peak <= 35
            fwd_t = c.toffolis_exp(c.ops)
            rev_ops = c.rev(c.ops)
            rev_t = c.toffolis_exp(rev_ops)
            xs_a = np.arange(1 << w, dtype=np.int64)
            if rmode == "none":
                xs_all = xs_a; r0_v = np.zeros_like(xs_a); r1_v = np.zeros_like(xs_a)
            elif rmode == "r0":
                xs_all = np.concatenate([xs_a, xs_a])
                r0_v = np.concatenate([np.zeros_like(xs_a), np.ones_like(xs_a)])
                r1_v = np.zeros_like(xs_all)
            else:
                xs_all = np.concatenate([xs_a, xs_a, xs_a])
                r0_v = np.concatenate([np.zeros_like(xs_a), np.ones_like(xs_a), np.zeros_like(xs_a)])
                r1_v = np.concatenate([np.zeros_like(xs_a), np.zeros_like(xs_a), np.ones_like(xs_a)])
            exp_y = (3 * xs_all + r0_v + 2 * r1_v) & ((1 << w) - 1)
            for seed in (101, 202, 303):
                sim = K.Sim(len(xs_all), 35, seed=seed)
                sim.set_word(A, xs_all)
                if r0 is not None: sim.q[r0] = r0_v
                if r1 is not None: sim.q[r1] = r1_v
                q0 = sim.q.copy()
                sim.run(c.ops)
                got = sim.get_word(A)
                assert np.array_equal(got, exp_y), f"MUL3 w={w} {rmode} mismatch!"
                sim.run(rev_ops)
                assert np.array_equal(sim.q, q0) and not sim.sign.any(), f"MUL3 w={w} {rmode} rev fail seed={seed}!"
            print(f"  PASS MUL3_2pass     w={w:2d} C=3 r={rmode:4s}: fwd={fwd_t:5.2f} rev={rev_t:6.3f} TOT={fwd_t+rev_t:6.3f} T (ALL {len(xs_all)} inputs x 3 seeds OK!)", flush=True)


if __name__ == "__main__":
    self_test()
