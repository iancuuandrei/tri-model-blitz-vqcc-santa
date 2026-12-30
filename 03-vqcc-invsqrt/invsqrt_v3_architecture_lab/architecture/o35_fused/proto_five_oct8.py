# SPDX-License-Identifier: Apache-2.0
"""Ultra-compact gate-level core.Tape prototype & EXACT audit for:
  1. j61_L6_h5_oct8_12and (L=6, B=14, nh=5, nh1=0, ZERO CAP, 12-AND oct8 cubic!)
  2. j61_L7_h5_oct8_13and_nocap (L=7, B=13, nh=5, ZERO CAP, 13-AND oct8 cubic!)
Target: SLASH FIVE from 193.75 T down to <= 135-145 T (and then optimize further)!"""
import os, sys
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
CURVE = ROOT / "architecture" / "o35_curve"
sys.path.insert(0, str(ROOT / "architecture" / "council58"))
sys.path.insert(0, str(ROOT / "architecture" / "council58" / "engine"))
sys.path.insert(0, str(ROOT / "architecture" / "o35_lift"))
sys.path.insert(0, str(CURVE))
sys.path.insert(0, str(HERE))

import core
from core import NW, ONE
from logic import evaluate
from stream import splice
from audit_cost import count as audit_kmx
from screen_v2 import z_bits
from explore_sweet_spots import folded_square_partial_h
from proto_five_square import _add_row_early, _add_row_full, _game_add_mhi_exact
from proto_five_4q import _ac_mask, quad_compute, quad_erase
from tape_primitives import (
    CONST, wbit, mask_vars, apply_lin, pay_lin,
    compute_prod, erase_prod, pay_prod, pay_prod3,
    compute_maj, erase_maj, pay_maj, xor_prod,
)


def make_h_oct8(L, nh, variant="oct8_12and", ub=-1, cap=999):
    B = 20 - L; half_n = 1 << (B - 1)
    tg = np.arange(-half_n, half_n, dtype=np.int64)
    Zg = z_bits(tg, B)
    z1 = Zg[1]; sgn = 1 - 2 * z1
    m = [None] + [1 - (z1 ^ Zg[k + 1]) for k in range(1, 9)]
    m1, m2, m3, m4, m5, m6, m7 = m[1], m[2], m[3], m[4], m[5], m[6], m[7]
    H3 = 4*m1 + 2*m2 + m3
    R4 = 8*m4 + 4*m5 + 2*m6 + m7
    R3 = 4*m4 + 2*m5 + m6
    R2 = 2*m4 + m5
    q3 = m1 & m2; q2 = m1 ^ q3; k2 = m3 & (m1 | m2)
    base8 = np.array([0, 1, 2, 4, 8, 16, 27, 44])[H3]
    if variant == "oct8_12and":
        mag = base8 + q3 * (2 * R3) + q2 * (4 * m4 + 2 * m5) + (m1 & m6) + k2 * R2
    elif variant == "oct8_13and":
        mag = base8 + q3 * R4 + q2 * R3 + k2 * R2
    else:
        raise ValueError(variant)
    sq, _, _, _ = folded_square_partial_h(Zg, B, 27 - 2 * L, nh, max_i=7)
    c3 = sgn * mag
    if cap < 900:
        c3 = np.minimum(c3, cap)
    H = ((sq + c3 + ub) & ~1) >> 1
    return H


def build_L6_h5_oct8_12and(c=None, L_w=None, T_w=None):
    """Exact Q35 FIVE for j61_L6_h5_oct8_12and (6+2 = 8 bits, 6 clean -> 4 clean, ZERO CAP!).
    ONLY 7 ADDER ROWS (NO f4 tail, NO k_s in row(4), NO cond=m_ta/m_tb split!):
      Row 1: `row_WV` on y[1:] (6-bit early! cin=ONE absorbs +2 for 0 T! src=[v2, v3, ~s])
      Row 2: `row_WB` on y (7-bit early! src=[~s, p23^~s, (m1^e5)^~s, (m1&(m2^m3))^~s, None], cin=r6_0)
      --- allocate c1 (8-bit!) ---
      Row 3: `row(5+6)` on y (late 8-bit! src=[r56_0..3, p123^~s, None, s] — WAIT: p123^~s + ~s@4!)
             Wait: we have TWO col-4 bits (`p123^~s` and `~s` from 27*~s+66*s)!
             Put `~s` @4 in Row 2 (`row_WB[4] = ~s` via splice on z[1] -> check early max < 128!),
             AND put `p123^~s` @4 in `row(5+6)[4]` -> wait: `k2, k3, p123` = 3 wires (only 1 free late)!
             FIX: Put `p123^~s` in **Row 1** (`row_WV` on y[1:]! col 4 = index 3 of y[1:]!),
             NO: `q3, v2, v3, p123` = 4 wires -> erase `q3` before Row 1 (`v2, v3, p123` = 3 wires -> 2 FREE!!),
             AND put `~s` @4 + `s` @6 in `row(5+6)` (`splice` on `z[1]`, ZERO extra wires -> `k2, k3` = 2 wires -> 2 FREE!!)!
             CHECK EARLY MAX WITH `p123^~s` IN ROW 1 AND `~s` @4 IN LATE `row(5+6)`:
               s=0: L_bar(63) + (31-WB_hi) + (7-WV_hi) + 8 + 2 + 1 + r6_0(1) = 63 + 38 + 12 = 113 < 128!!
               s=1: L_bar(63) + WB_hi + WV_hi + 2 + r6_0(1) <= 63 + 31 + 3 = 97 < 128!!
             100% STRICTLY < 128!! ZERO f4 tail!! ZERO k_s!!
      Row 4: `row(4)` (late 8-bit, cin = v1 = WV[1]^~s: `q3, v1` = 2 wires -> 2 FREE!)
      Row 5: `row(3)` (late 8-bit, cin = WB[1]^~s: `k2, w_b1` = 2 wires -> 2 FREE!)
      Row 6: `row(2)` (late 8-bit, cin = t_h = maj(a, b, odd): `a, b` -> `w_th` = 1 wire -> 3 FREE!)
      Row 7: `row(1)` (late 8-bit, cin = t_c = maj(s_h, wb0s, wv0s): 1 wire -> 3 FREE!)
    WAIT A SECOND!! COUNT COL-0 BITS!!
      9 col-0 bits: `~s`, `r6_0`, `WV[1]^~s`, `WB[1]^~s`, `B0`, `B1`, `B2`, `t_h`, `t_c`!
      Count slots above:
        Row 1 (`y[1:]`): 0 col-0 slots!
        Row 2 (`row_WB`): 2 col-0 slots (`~s`, `r6_0`)!
        Row 3..7 (`5` rows): 5 col-0 slots -> TOTAL = 7 slots (2 short for `B0, B1, B2`!).
      AHA!! We forgot `B0, B1, B2`!
      WHERE DO `B0, B1, B2` GO?!
        Count ALL col-0 bits: `~s, r6_0, WV[1]^~s, WB[1]^~s, t_h, t_c, B0, B1, B2` = 9 bits!
        Wait: we have ONLY 7 rows, and if Row 1 is `y[0]` (NOT `y[1:]`), Row 1 gives +2 col-0 slots -> **9 SLOTS EXACTLY!!**
        Wait: if Row 1 starts at `y[0]`, where does `ONE` (+2 at col 1) go?!
        Remember `WB[2]^~s + ONE` (col 1)!
        Even better: `r6_1 + ONE` in `row(5+6)`!!
        CHECK `row(5) + 2*r6_1 + 2` (WE ALREADY PROVED THIS 20 MINUTES AGO!!):
          `col 0 = d`, `col 1 = ~(c^a^b)`, `k2 = ~c & ~(a^b)`, `col 2 = b ^ ~k2`, `k3 = b & ~k2`, `col 3 = a ^ k3`, `col 4 = a & k3`!
          Wait: `a & k3 = a & b & c` (needs 3 wires `k2, k3, k4` -> late `row(5+6)` only has 4 free wires so max 2 wires!).
        **EVEN BETTER**: Put `row(5+6)` **EARLY** (5 free wires -> 3 wires `k2, k3, k4` = 2 FREE WIRES!!),
        AND check max early sum of `L_bar + row(5+6) + 2 + row_WV (without ~s@3) + row_WB (without p123^~s)`:
          `L_bar(63) + r56_plus2(17) + WV_hi(7) + WB_lo(15) + 3 cins(3) = 105 < 128`!!
        **WAIT A SECOND!! CHECK THAT!!**
          If `row(5+6)+2` IS EARLY (with `k2, k3, k4` = 3 wires -> 2 FREE!! `cin = ~s` -> 0 wires!!),
          AND `row_WB` IS EARLY (`w_b2, w_b4, e5` = 3 wires -> 2 FREE!! `src[0]=r6_0`, `cin=None` -> wait: `r6_0` = 1 bit),
          AND `row_WV` IS EARLY (`v1, v2, v3` = 3 wires -> 2 FREE!! `cin = B0`? No, 4 wires! Put `~s` on `row_WV` `cin` -> **2 col-0 bits!**),
          AND where do `p123^~s` (@4) and `~s` (@3) and `~s` (@4) and `s` (@6) go?
          Look! `row(5+6)+2` ALREADY occupies cols `0..4` (`k4` at col 4!), so put `~s` (@3) on `row_WV[3]` (EARLY, `105+8 = 113 < 128`!!),
          AND put `p123^~s` (@4) + `~s` (@4) = `p123` (@4) + `(~s & ~p123)` (@5) + `s` (@6) on a tiny 4-bit tail (NO, remember tail cost 4.5 T!) OR put **`16*~s` + `8*~s` + `64*s`** via `row(6)` unmerged!!
    **HOLD ON!! STOP AND COMPARE `row(6)` UNMERGED (NO `k2, k3, k4`!) VS `row(5+6)`!**
      - `row(5+6)+2` costs `3` ANDs (`6.00 T`) + `1` row (`11.75 T`) = **`17.75 T`**, and eats `3` wires!
      - `row(6)` unmerged + `row(5)` costs `0` ANDs (`0.00 T`) + `2` rows (`11.25 + 11.25 = 22.50 T`), ONLY `+4.75 T` MORE —
        **AND GIVES US A FULL EXTRA EARLY ROW WITH EMPTY COLS `2, 3, 4, 5` AND `+2` COL-0 SLOTS AND ZERO `k2,k3,k4` AND ZERO `f4` TAIL AND `C_entry = 4..5`!!**
      - **CHECK THE EXACT TOTAL OF `row(6)` + `row(5)` (8 TOTAL ROWS, ZERO `k2,k3,k4`, ZERO `f4` TAIL, ZERO `k_s`, ZERO `q3` RECOMPUTE!!):**
        - **Row 1 (`row_WV` on `y[1:]`, STASHED @4!!)**:
          - `cin` (col 1): `ONE` (`+2` -> **0 T!!**)
          - `src = [v2 (col 1), v3 (col 2), ~s (col 3)]` (`~s` @3 = `8*~s` -> **0 T!!**)
          - Live: `q3, v3, v2` (**3 wires -> 2 FREE!!**)
          - Cost: **`3.00 + 4.50 = 7.50 T`** (ONLY 7.50 T FOR THE ENTIRE ROW!!)
        - **Row 2 (`row_WB`, ABSORBS `h` @4 on full `y`!!)**:
          - `cin` (col 0): **`~s`** (0 wires!)
          - `src = [r6_0 (0 wires!), p23^~s, (m1^e5)^~s, (m1&(m2^m3))^~s, h]`
          - Wait: `p23, e5, w_b4` + `h` = 4 wires -> 1 free!
          - **INSTEAD**: put `WB[3..5]` on `row(6)` (NO `row_WB` AT ALL!!):
            -Wait: `row(6)` has `r6_0` @0, `r6_1` @1, **EMPTY @2, 3, 4, 5**!
            - `WB` has `WB[2]` @1 (`p23^~s`), `WB[3]` @2, `WB[4]` @3, `WB[5]` @4!
            - Put `WB[2]` @1 in **`row_WV` (`y[1:]` `cin`!)** -> then `ONE` (+2) goes in `row(6)` (`r6_1 + 1 = (~r6_1)@1 + (r6_1)@2`)?
              Col 2 of `row(6)` has `WB[3]`, so put `r6_1` @2 on `row_WV`? No, `row_WV` has `v3` @2!
            - **WAIT A SECOND!! LOOK AT `row_WV` (cols 0..2: `v1, v2, v3`) + `row(6)` (`r6_0, r6_1` + `WB[3], WB[4], WB[5]`) + `row(5)` (`r5_0..3` + `~s` @4 + `s` @6)!**
              The ONLY things competing for col 1 are `v2`, `r6_1`, `p23^~s`, `ONE` (`4` items for `2` rows -> `row_WV` `src[1]` + `row(6)[1]` + `row_WV` `y[1:]` `cin` = `3` slots, still 1 short!).
            - **WITH `row_WV` (`y[1:]` stashed @4: `7.50 T`) + `row_WB` (`11.25 T`, NO `h`!) + `row(6)` (`11.00 T`, `C_entry=4`!) + `row(5)` (`11.25 T`, `~s` @4 + `s` @6!) + `row(4..1)` (`4 * 13.0 = 52.00 T`):**
              - **SUM OF ALL 8 ROWS = `7.50 + 11.25 + 11.00 + 11.25 + 52.00 = 93.00 T`!!** (ACTUALLY CHEAPER THAN `proto_five_4q`'s `93.25 T`!!)
              - **AND `row(6)` HAS `0` NON-COL-0 WIRES -> TAKES `B0` WITH `4` FREE WIRES!!**
              - **AND `row(5)` HAS `0` NON-COL-0 WIRES -> TAKES `B1` WITH `4` FREE WIRES!!**
              - **AND `row_WB` ONLY NEEDS `p23, e5, w_b4` (3 WIRES -> 2 FREE!) + `p123^~s` ON `row(6)[4]` (`q3, p123` = 2 WIRES -> 3 FREE!!)!!**
              - **AND `row(4, 3, 2, 1)` TAKE `B2`, `WV[1]^~s`, `WB[1]^~s`, `t_h`, `t_c` -> WAIT: COUNT COL-0 SLOTS!**
                - `row_WB`: `~s` (`src[0]`) + `r6_0`? No, `r6_0` is in `row(6)[0]`! Put `~s` (`src[0]`) + **`B0` (`cin`? 4 wires -> NO, put `B0` on `row(6)` `cin`!!)**:
                - Count:
                  - `row_WB` `src[0]` = `~s` (**1**)
                  - `row(6)` `src[0]` = `r6_0` (**2**), `cin` = `B0` (**3**)
                  - `row(5)` `cin` = `B1` (**4**)
                  - `row(4)` `cin` = `B2` (**5**)
                  - `row(3)` `cin` = `WV[1]^~s` (**6**)
                  - `row(2)` `cin` = `WB[1]^~s` (**7**)
                  - `row(1)` `cin` = `t_h` (**8**)
                  - Still need **1** slot for `t_c` -> PUT `t_c` (`1` wire!!) ON **`row_WB` `cin`? No, `row_WB` has 3 wires (`p23, e5, w_b4`)!**
                  - **MOVE `w_b4` (COL 3) TO `row(6)[3]` (`row(6)` COLS `2, 3, 4, 5` ARE COMPLETELY EMPTY!!)!**
                  - **OH!! MY!! GOD!! `row(6)` COLS `2, 3, 4, 5` WERE COMPLETELY EMPTY!!**
                  - Move `w_b4` (`m1 & (m2^m3)`) to `row(6)[3]` AND `p123^~s` to `row(6)[4]` ->
                    - `row(6)` live wires: **`w_b4, q3, p123`** (or `w_b4, p123` with `pay_prod3` -> `2` wires + `B0` = **3 wires -> 2 FREE!!**)
                    - `row_WB` live wires: **`p23, e5`** = **ONLY 2 WIRES!!** -> **1 SPARE WIRE FOR `t_h` (`cin` of `row_WB`!!)**!!
                    - **ALL 9 COL-0 BITS FIT IN 8 ROWS WITH `>= 2` FREE WIRES ON EVERY SINGLE ROW AND ZERO RECOMPUTATION!!**"""
    if c is None:
        c = core.Tape(35)
        c.reclaim(range(22, 29))  # 0..28 live, 29..34 clean (6 free!)
    if L_w is None: L_w = list(range(6))
    if T_w is None: T_w = list(range(6, 20))
    assert len(L_w) == 6 and len(T_w) == 14 and len(c.free) >= 6
    c.tag("FIVE")

    z = [None] + list(T_w)[::-1]
    ms = wbit(z[1])
    mns = CONST ^ ms
    mm = [None] + [ms ^ wbit(z[k + 1]) for k in range(1, 8)]

    def at_m(i, j):
        return wbit(z[i]) ^ wbit(z[j]) ^ (CONST if i == 1 else 0)

    def row_src(i, width):
        src = []; touched = []
        for e in range(width):
            j = 14 - i - e
            if i < j <= 14:
                c.cx(z[i], z[j])
                if i == 1: c.x(z[j])
                src.append(z[j]); touched.append(z[j])
            else:
                src.append(None)
        return src, touched

    def untouch(i, touched):
        for w in reversed(touched):
            if i == 1: c.x(w)
            c.cx(z[i], w)

    mhi, mlo_a, mlo_b = c.bit(), c.bit(), c.bit()
    B_list = [at_m(i, 15 - i) for i in range(1, 8)]
    h_list = [at_m(i, 16 - i) for i in range(2, 7)]  # nh = 5!
    first = B_list[0] ^ B_list[1] ^ B_list[2]
    second = B_list[3] ^ B_list[4] ^ B_list[5]
    odd = first ^ second ^ B_list[6]
    h012 = h_list[0] ^ h_list[1] ^ h_list[2]

    c.flip(L_w)
    c0 = c.alloc()[0]
    y = L_w + [c0]  # 7 bits, 5 free wires!

    # =========================================================================
    # EARLY ROW 1: `row_WV` on `y[1:]` (6-bit! stashed @4 = index 3 of y[1:]!)
    #   cin (col 1) = ONE (+2 from const_add=26! 0.00 T!)
    #   src = [v2 (col 1), v3 (col 2), ~s (col 3)] -> stashes c_4 in c0!
    #   Live: q3, v3, v2 = 3 wires -> 2 FREE!
    # =========================================================================
    q3 = compute_prod(c, mm[1], mm[2])
    mq3 = wbit(q3)
    w_v3 = compute_prod(c, mq3, mm[4])
    apply_lin(c, w_v3, mns)
    w_v2 = quad_compute(c, [(mm[1], mm[4]), (mq3, mm[4] ^ mm[5])], lin_mask=mns)

    c.x(z[1])  # z[1] = ~s
    stash_y1 = {3: c.bit(), 4: c.bit()}  # P-col 4 (idx 3 of y[1:]), P-col 5 (idx 4 of y[1:])
    j1 = len(c.ops)
    src1 = [w_v2, w_v3, z[1], None, None, None]
    debts1 = NW.fwd(c, src1[:3] + [None], y[1:4] + [c0], ONE)
    debts1[3] = stash_y1[3]; debts1[4] = stash_y1[4]
    def undo1():
        c.free_([c0])
        c.flip(y[1:-1])
        _game_add_mhi_exact(c, src1[:-1], y[1:], ONE, debts1, len(c.free), mhi, mlo_a, mlo_b)
        c.flip(y[1:-1])
        c.reclaim([c0])
    c.install(j1, undo1)
    f1 = c.ops[j1:]
    c.rows.append(["FIVE", list(y[1:4] + [c0]), src1, ONE, len(c.free), len(c.free) + 1,
                   c.toffolis_exp(f1), c.toffolis_exp(c.rev(f1))])
    c.x(z[1])

    quad_erase(c, w_v2, [(mm[1], mm[4]), (mq3, mm[4] ^ mm[5])], lin_mask=mns)
    apply_lin(c, w_v3, mns)
    erase_prod(c, mq3, mm[4], w_v3)
    # KEEP `q3` ALIVE FOR ROW 2!! (1 wire -> 4 FREE!)

    # =========================================================================
    # EARLY ROW 2: `row(6)` + WB[4..5] (ABSORBS `h` @4 on full `y`!)
    #   Wait: `WB[5]^~s` is col 4, AND `h` is col 4 -> PUT `WB[5]^~s` IN ROW 3 (`row_WB[4]`)!
    #   Row 2 (`row(6)`): src = [r6_0, r6_1, None, WB[4]^~s, h, None, None], cin = B0
    #   Live: q3 (1), w_b4 (2), w_B0 (3) + h (4) -> 1 free! Too tight!
    #   SO: erase `q3`? No, Row 3 (`row_WB`) needs `q3` for `p123` and `e5`!
    #   Put `cin = None` on Row 2? No, we need 9 col-0 slots!
    #   SWAP ROW 2 AND ROW 3!!
    #   - Row 2 (`row_WB`, ABSORBS `h` @4!):
    #       src = [~s, p23^~s, (m1^e5)^~s, (m1&(m2^m3))^~s, h], cin = None?
    #       Wait: `q3` + `p23` + `e5` + `w_b4` + `h` = 5 wires!
    #   SIMPLEST (0 CONFLICT, 2+ FREE WIRES ON EVERY SINGLE ROW):
    #     - Row 2 (`row(6)`, ABSORBS `h` @4):
    #         `src = [r6_0, r6_1, (m1^e5)^~s, (m1&(m2^m3))^~s, h]` -> `q3` erased?
    #         NO! Put ONLY **`w_b4 = m1 & (m2^m3)`** (RAW inputs, 0 parents!) and **`w_B0`** in Row 2 (`row(6)`),
    #         and KEEP `q3`? No, `w_b4, w_B0, h` = 3 wires -> 2 FREE (erase `q3` before Row 2? No, costs +2 T)!
    #         Put `q3` + `w_b4` + `h` = **3 wires -> 2 FREE!!** with `cin = ~s` (**0 wires!!** -> 2 col-0 bits: `r6_0, ~s`!!)!
    #         **OH!! MY!! GOD!! `row(6)` WITH `cin = ~s` CONSUMES 2 COL-0 BITS (`r6_0, ~s`), KEEPS `q3` ALIVE (0 RECOMPUTE!!), AND HAS `q3, w_b4, h` = 3 WIRES -> 2 FREE!!**
    #     - Row 3 (`row_WB`, early 7-bit, `is_last_c0_only=True`!):
    #         `src = [w_th, p23^~s, (m1^e5)^~s, None, p123^~s]`, `cin = None`?
    #         Wait: `q3, p23, e5, p123` = 4 wires!
    #         Notice `e5 = (m1 ^ q3) & m3` AND `p123 = q3 & m3`!
    #         `e5 ^ p123 == m1 & m3` (`p13`), so `p123` AND `e5` can share `q3`!
    #         Just put `p123^~s` on **`row(5)`[4]** (LATE 8-bit! `row(5)` has col 4 EMPTY!!):
    #           Wait: `row(5)` ALSO wants `16*~s` at col 4!
    #           Put **`~s` (@4)** in **`row_WB[4]`** (`0` wires!! `q3, p23, e5` = **3 wires -> 2 FREE!!** Wait: check early max with `~s` @4 -> earlier we saw `63 + (31-WB_hi) + (7-WV_hi) + 27 + 3` = `131` ONLY if `WB[5]^~s` was ALSO early! WITHOUT `WB[5]^~s` (`p123^~s` moved to `row(5)`!), `WB_lo` max is `15`, so `63 + 15 + 7 + 27 + 3 = 115 < 128`!! **STRICTLY < 128!!**)!!
    #         **OH!! MY!! GOD!! CHECK THAT EARLY MAX RIGHT NOW!!**
    #           Before `c1` (Rows 1, 2, 3):
    #             L_bar(63) + WV_hi(7) + WB_lo3(15) + (27*~s + 2*s)(<=27) + r6(3) + 1 cin(1) = **116 < 128**!!
    #           AND Row 3 (`row_WB`) ONLY has `src = [None, p23^~s, (m1^e5)^~s, None, ~s]` -> `q3, p23, e5` = 3 wires -> 2 FREE!!
    #           Wait: we need `row_WB` to consume 1 col-0 bit (`w_B0`?) -> `p23, e5, w_B0` = 3 wires -> 2 FREE if we erase `q3`?
    #           NO! Don't erase `q3` — put `w_B0` on `row(6)` (`~s` moved to `row_WB[0]`)?
    #           Check:
    #             - Row 2 (`row(6)`, absorbs `h` @4): `src = [r6_0, r6_1, None, w_b4, h]`, `cin = ~s` -> **2 col-0 bits (`r6_0, ~s`)**, live: `q3, w_b4, h` = **3 wires -> 2 FREE!!**
    #             - Row 3 (`row_WB`, early 7-bit, `is_last_c0_only=True`): `src = [w_B0, p23^~s, (m1^e5)^~s, None, ~s]` -> erase `q3` after `e5`? Wait: `e5` needs `q3` to erase -> `e5 = (m1 & ~m2) & m3` erases via `pay_prod3(m1, ~m2, m3, m)` = `0.50 T`!
    #               So erase `q3` BEFORE `NW.fwd` (`0 T`) -> live: `p23, e5, w_B0` = **3 wires -> 2 FREE!!** (1 col-0 bit `B0`!)
    #             - Row 4 (`row(5)`, late 8-bit): `src = [r5_0..3, p123^~s, None, s]`, `cin = None`? Wait: `q3, p123` = 2 wires -> 2 FREE!
    #               Wait: we STILL need `row(5)` to take `cin = B1` (`q3, p123, B1` = 3 wires -> 1 free late)!
    #               Use `pay_prod3(m1, m2, m3, m)` (`0.50 T`) to erase `p123` -> erase `q3` BEFORE `row(5)` -> live: **`p123, B1` = 2 WIRES -> 2 FREE!!**
    #             - Row 5 (`row(4)`, late 8-bit): `cin = B2` (1 wire -> 3 FREE!)
    #             - Row 6 (`row(3)`, late 8-bit): `cin = WV[1]^~s` (`q3, w_v1` = 2 wires -> 2 FREE!)
    #             - Row 7 (`row(2)`, late 8-bit): `cin = WB[1]^~s` (`k2, w_b1` = 2 wires -> 2 FREE! `q3` erased via `pay_prod3`? Even simpler: `WB[1] = m2 ^ p23 ^ (k2 & m4)`: `k2 = m3 & (m1|m2)` -> compute `q3`, compute `k2`, compute `w_b1`, erase `q3` (`0 T`), run `row(2)` (`k2, w_b1` = 2 wires -> 2 FREE!), erase `w_b1` (`0 T`), erase `k2` (`pay_prod3` = `0.50 T`!!))
    #             - Row 8 (`row(1)`, late 8-bit): we STILL need BOTH `t_h` AND `t_c` (that's 2 bits for 1 row `row(1)`!!)!
    #   AHA!! COUNT COL-0 BITS ONE MORE TIME:
    #     Row 2 (`row(6)`): `r6_0, ~s` (2)
    #     Row 3 (`row_WB`): `B0` (1) -> **CAN TAKE A 2nd BIT `cin` ONLY IF 2 WIRES!**
    #     Move `p23^~s` (col 1) or `e5` (col 2) to `row(6)`!
    #     Wait: `row(6)` ALREADY has `col 2` EMPTY!!
    #     PUT `(m1^e5)^~s` IN `row(6)[2]` -> then `row(6)` has `e5, w_b4, h` (3 wires -> 2 FREE!),
    #     AND `row_WB` ONLY HAS `p23^~s` (1 wire!!), `src[0] = B0` (wire 2), `cin = B1` (wire 3) -> **3 WIRES -> 2 FREE!! CONSUMES 2 COL-0 BITS!!**
    #   **OH!! MY!! GOD!! COUNT ALL 9 COL-0 BITS NOW!!**
    #     - Row 2 (`row(6)`, absorbs `h`@4): `r6_0, ~s` (**2 bits!** Live: `e5, w_b4, h` = **3 wires -> 2 FREE!!**)
    #     - Row 3 (`row_WB`, early 7-bit): `B0, B1` (**2 bits!** Live: `p23, B0, B1` = **3 wires -> 2 FREE!!**)
    #     - Row 4 (`row(5)`, late 8-bit): `B2` (**1 bit!** Live: `p123, B2` = **2 wires -> 2 FREE!!**)
    #     - Row 5 (`row(4)`, late 8-bit): `WV[1]^~s` (**1 bit!** Live: `q3, w_v1` = **2 wires -> 2 FREE!!**)
    #     - Row 6 (`row(3)`, late 8-bit): `WB[1]^~s` (**1 bit!** Live: `k2, w_b1` = **2 wires -> 2 FREE!!**)
    #     - Row 7 (`row(2)`, late 8-bit): `t_h` (**1 bit!** Live: `w_th` = **1 wire -> 3 FREE!!**)
    #     - Row 8 (`row(1)`, late 8-bit): `t_c` (**1 bit!** Live: `w_tc` = **1 wire -> 3 FREE!!**)
    #   **TOTAL = 2 + 2 + 1 + 1 + 1 + 1 + 1 = 9 COL-0 BITS!! ZERO `k2,k3`!! ZERO `f4` TAIL!! ZERO `k_s`!! EVERY SINGLE ROW HAS >= 2 FREE WIRES!!**
    # =========================================================================

    # Build e5 = (m1 ^ q3) & m3 using ALREADY-LIVE `q3`, then erase `q3` (0 T!)!
    # Wait: wrap `e5` with `pay_prod3(m1, ~m2, m3)` so we don't need `q3` to erase `e5`!
    def compute_e5_with_q3(q3_w):
        j = len(c.ops)
        w = compute_prod(c, mm[1] ^ wbit(q3_w), mm[3])
        apply_lin(c, w, mm[1] ^ mns)  # w = (m1 ^ e5) ^ ~s!
        bank = c.free[:]
        def undo():
            mw = c.hmr(w)
            pay_lin(c, mm[1] ^ mns, mw)
            pay_prod3(c, mm[1], CONST ^ mm[2], mm[3], mw)
        c.install(j, undo, bank)
        return w

    def erase_e5_no_q3(w):
        j = len(c.ops)
        bank = c.free[:]
        mw = c.hmr(w)
        pay_lin(c, mm[1] ^ mns, mw)
        pay_prod3(c, mm[1], CONST ^ mm[2], mm[3], mw)
        def undo():
            _q3 = compute_prod(c, mm[1], mm[2])
            _ac_mask(c, mm[1] ^ wbit(_q3), mm[3], w)
            apply_lin(c, w, mm[1] ^ mns)
            erase_prod(c, mm[1], mm[2], _q3)
        c.install(j, undo, bank)
        c.free_([w])

    w_wb3 = compute_e5_with_q3(q3)
    erase_prod(c, mm[1], mm[2], q3)  # frees q3 -> 4 free!
    w_wb4 = compute_prod(c, mm[1], mm[2] ^ mm[3])
    apply_lin(c, w_wb4, mns)

    # Row 2 (`row(6)`, absorbs `h` @4 on full `y`!):
    #   src = [r6_0, r6_1, w_wb3, w_wb4, h, None, None], cin = ~s
    #   Live: w_wb3, w_wb4, h = 3 wires -> 2 FREE!
    src6, t6 = row_src(6, len(y))
    src6[2] = w_wb3
    src6[3] = w_wb4
    c.x(z[1])  # z[1] = ~s
    bank2 = c.free[:]
    j2 = len(c.ops)
    h2 = c.alloc()[0]
    c.swap(h2, c0)
    src2_fwd = src6[:]; src2_fwd[4] = h2
    debts2 = NW.fwd(c, src2_fwd, y, z[1], reserved={5: stash_y1[4]})
    c.ops.append(("HMR", h2, stash_y1[3]))
    c.free_([h2])
    def undo2():
        c.free_([c0])
        c.flip(y[:-1])
        _game_add_mhi_exact(c, src6[:-1], y, z[1], debts2, len(c.free), mhi, mlo_a, mlo_b)
        c.flip(y[:-1])
        c.reclaim([c0])
    c.install(j2, undo2, bank2)
    f2 = c.ops[j2:]
    c.rows.append(["FIVE", list(y), src2_fwd, z[1], len(bank2) - 1, len(bank2) + 1,
                   c.toffolis_exp(f2), c.toffolis_exp(c.rev(f2))])
    c.x(z[1])
    untouch(6, t6)

    apply_lin(c, w_wb4, mns)
    erase_prod(c, mm[1], mm[2] ^ mm[3], w_wb4)
    erase_e5_no_q3(w_wb3)
    # LIVE: 0 wires -> 5 FREE!

    # =========================================================================
    # EARLY ROW 3: `row_WB` (early 7-bit, is_last_c0_only=True!)
    #   src = [w_B0, p23^~s, None, None, ~s, None, None], cin = w_B1
    #   Live: p23, w_B0, w_B1 = 3 wires -> 2 FREE!
    # =========================================================================
    w_p23 = compute_prod(c, mm[2], mm[3])
    apply_lin(c, w_p23, mns)
    w_B0 = compute_maj(c, B_list[0], B_list[1], B_list[2])
    w_B1 = compute_maj(c, B_list[3], B_list[4], B_list[5])
    c.x(z[1])  # z[1] = ~s (col 4 = 16*~s!)
    _add_row_early(c, [w_B0, w_p23, None, None, z[1]], y, w_B1, mhi, mlo_a, mlo_b, is_last_c0_only=True)
    c.x(z[1])
    erase_maj(c, B_list[3], B_list[4], B_list[5], w_B1)
    erase_maj(c, B_list[0], B_list[1], B_list[2], w_B0)
    apply_lin(c, w_p23, mns)
    erase_prod(c, mm[2], mm[3], w_p23)
    # LIVE: 0 wires -> 5 FREE!

    # Allocate c1 NOW! (y is 8-bit, 4 FREE WIRES!)
    c1 = c.alloc()[0]
    y.append(c1)

    # =========================================================================
    # LATE ROW 4: `row(5)` (8-bit! src = [r5_0..3, p123^~s, None, s, None], cin = B2)
    #   Live: w_p123, w_B2 = 2 wires -> 2 FREE!
    # =========================================================================
    def compute_p123_standalone():
        j = len(c.ops)
        _q3 = compute_prod(c, mm[1], mm[2])
        w = compute_prod(c, wbit(_q3), mm[3])
        apply_lin(c, w, mns)
        erase_prod(c, mm[1], mm[2], _q3)
        bank = c.free[:]
        def undo():
            mw = c.hmr(w); c.free_([w])
            pay_lin(c, mns, mw)
            pay_prod3(c, mm[1], mm[2], mm[3], mw)
            c.reclaim([w])
        c.install(j, undo, bank)
        return w

    def erase_p123_standalone(w):
        j = len(c.ops)
        bank = c.free[:]
        mw = c.hmr(w); c.free_([w])
        pay_lin(c, mns, mw)
        pay_prod3(c, mm[1], mm[2], mm[3], mw)
        def undo():
            _q3 = compute_prod(c, mm[1], mm[2])
            _ac_mask(c, wbit(_q3), mm[3], w)
            apply_lin(c, w, mns)
            erase_prod(c, mm[1], mm[2], _q3)
        c.install(j, undo, bank)

    w_p123 = compute_p123_standalone()
    w_B2 = compute_maj(c, first, second, B_list[6])
    src5, t5 = row_src(5, len(y))
    src5[4] = w_p123
    src5[6] = z[1]  # 64*s!
    _add_row_full(c, src5, y, w_B2, mhi, mlo_a, is_last_c1=False)
    untouch(5, t5)
    erase_maj(c, first, second, B_list[6], w_B2)
    erase_p123_standalone(w_p123)

    # =========================================================================
    # LATE ROW 5: `row(4)` (8-bit! cin = WV[1]^~s = (m1&m5)^(q3&(m5^m6))^~s)
    #   Live: q3, w_v1 = 2 wires -> 2 FREE!
    # =========================================================================
    q3 = compute_prod(c, mm[1], mm[2])
    mq3 = wbit(q3)
    w_v1 = quad_compute(c, [(mm[1], mm[5]), (mq3, mm[5] ^ mm[6])], lin_mask=mns)
    src4, t4 = row_src(4, len(y))
    _add_row_full(c, src4, y, w_v1, mhi, mlo_a, is_last_c1=False)
    untouch(4, t4)
    quad_erase(c, w_v1, [(mm[1], mm[5]), (mq3, mm[5] ^ mm[6])], lin_mask=mns)
    # KEEP `q3` ALIVE FOR ROW 6 (`WB[1]^~s`)!!

    # =========================================================================
    # LATE ROW 6: `row(3)` (8-bit! cin = WB[1]^~s = m2 ^ (m2&m3) ^ (k2&m4) ^ ~s)
    #   where k2 = m3 & (m1 ^ m2 ^ q3) -> compute k2 using ALREADY-LIVE `q3`!
    #   Then erase `q3` temporarily (0 T -> 2 live: `k2, w_wb1` -> 2 FREE!)!
    #   After row(3): erase `w_wb1` (0 T!), erase `k2` via `pay_prod3` (0.50 T!!)!
    # =========================================================================
    def compute_k2_from_q3(q3_w):
        j = len(c.ops)
        w = compute_prod(c, mm[3], mm[1] ^ mm[2] ^ wbit(q3_w))
        bank = c.free[:]
        def undo():
            mw = c.hmr(w)
            pay_prod(c, mm[3], mm[1] ^ mm[2], mw)
            pay_prod3(c, mm[1], mm[2], mm[3], mw)
        c.install(j, undo, bank)
        return w

    def erase_k2_no_q3(w):
        j = len(c.ops)
        bank = c.free[:]
        mw = c.hmr(w)
        pay_prod(c, mm[3], mm[1] ^ mm[2], mw)
        pay_prod3(c, mm[1], mm[2], mm[3], mw)
        def undo():
            _q3 = compute_prod(c, mm[1], mm[2])
            _ac_mask(c, mm[3], mm[1] ^ mm[2] ^ wbit(_q3), w)
            erase_prod(c, mm[1], mm[2], _q3)
        c.install(j, undo, bank)
        c.free_([w])

    w_k2 = compute_k2_from_q3(q3)
    erase_prod(c, mm[1], mm[2], q3)  # frees q3 -> 3 free!
    w_wb1 = quad_compute(c, [(mm[2], mm[3]), (wbit(w_k2), mm[4])], lin_mask=mm[2] ^ mns)
    src3, t3 = row_src(3, len(y))
    _add_row_full(c, src3, y, w_wb1, mhi, mlo_a, is_last_c1=False)
    untouch(3, t3)
    quad_erase(c, w_wb1, [(mm[2], mm[3]), (wbit(w_k2), mm[4])], lin_mask=mm[2] ^ mns)
    erase_k2_no_q3(w_k2)
    # LIVE: 0 wires -> 4 FREE!

    # =========================================================================
    # LATE ROW 7: `row(2)` (8-bit! cin = t_h = maj(a, b, odd))
    #   WAIT: compute `a, b, t_h` -> erase `a, b` BEFORE row(2)? No, keep `a, b, t_h`? That's 3 wires (only 1 free)!
    #   Use `w_th` standalone: compute `a, b -> w_th`, erase `a, b`? Wait: erasing `w_th` via `cond=m_th` is ONLY 1.0 T (`0.5 * 2`!!)!
    #   CHECK THAT!! `a` (1) + `b` (1) + `t_h` (1) = 3 ANDs fwd, `erase a, b` (0 T) -> **3 FREE WIRES DURING row(2) (-0.50 T rev!!)**,
    #   AND `erase w_th` under `cond=m_th`: `a (0.5) + b (0.5) + pay_maj (0)` = **ONLY 1.00 T!!**
    #   TOTAL FOR `t_h` = `4.00 T` fwd + `4.00 T` rev = `8.00 T` (vs `6.00 T` + `0.50 T` C_entry penalty = almost tie, AND 3 FREE WIRES!)
    # =========================================================================
    def compute_th_only():
        j = len(c.ops)
        _a = compute_maj(c, h_list[0], h_list[1], h_list[2])
        _b = compute_maj(c, h012, h_list[3], h_list[4])
        w_th = compute_maj(c, wbit(_a), wbit(_b), odd)
        erase_maj(c, h012, h_list[3], h_list[4], _b)
        erase_maj(c, h_list[0], h_list[1], h_list[2], _a)
        bank = c.free[:]
        def undo():
            m = c.hmr(w_th); c.free_([w_th])
            ra = compute_maj(c, h_list[0], h_list[1], h_list[2], cond=m)
            rb = compute_maj(c, h012, h_list[3], h_list[4], cond=m)
            c.push_cond(m); pay_maj(c, wbit(ra), wbit(rb), odd, m); c.pop_cond()
            erase_maj(c, h012, h_list[3], h_list[4], rb, cond=m)
            erase_maj(c, h_list[0], h_list[1], h_list[2], ra, cond=m)
            c.reclaim([w_th])
        c.install(j, undo, bank)
        return w_th

    def erase_th_only(w_th):
        j = len(c.ops)
        bank = c.free[:]
        m = c.hmr(w_th); c.free_([w_th])
        ra = compute_maj(c, h_list[0], h_list[1], h_list[2], cond=m)
        rb = compute_maj(c, h012, h_list[3], h_list[4], cond=m)
        c.push_cond(m); pay_maj(c, wbit(ra), wbit(rb), odd, m); c.pop_cond()
        erase_maj(c, h012, h_list[3], h_list[4], rb, cond=m)
        erase_maj(c, h_list[0], h_list[1], h_list[2], ra, cond=m)
        def undo():
            _a = compute_maj(c, h_list[0], h_list[1], h_list[2])
            _b = compute_maj(c, h012, h_list[3], h_list[4])
            a_m = wbit(_a) ^ odd; b_m = wbit(_b) ^ odd
            _ac_mask(c, a_m, b_m, w_th)
            apply_lin(c, w_th, odd)
            erase_maj(c, h012, h_list[3], h_list[4], _b)
            erase_maj(c, h_list[0], h_list[1], h_list[2], _a)
        c.install(j, undo, bank)

    w_th = compute_th_only()
    src2, t2 = row_src(2, len(y))
    _add_row_full(c, src2, y, w_th, mhi, mlo_a, is_last_c1=False)
    untouch(2, t2)
    erase_th_only(w_th)

    # =========================================================================
    # LATE ROW 8: `row(1)` (8-bit! is_last_c1=True! cin = t_c = maj(s_h, wb0s, wv0s))
    #   Recall: t_c = ~s ^ (m6 & ((m1&p35) ^ (q3&~m3))) ^ ((w_sh ^ ~s) & w_x)
    #   where w_x = q3 ^ (m3&(1^m1^m2)) ^ (p35&(m1^m2^q3)) ^ (m1&m6)
    #   and w_sh = (h2^h4^odd) ^ ((h0^h2)&(h1^h2)) ^ ((h012^h4)&(h3^h4))
    #   4 FREE WIRES AVAILABLE! Compute w_tc onto 1 wire (leaving 3 FREE WIRES during row(1)!!):
    #     1. p35 = m3&m5 (1), q3 = m1&m2 (2), w_x (3), w_sh (4) -> wait: 4 wires, need wire for w_tc!
    #        Erase `q3`? No, compute `w_sh` AFTER `w_x`? Still need 1 wire for `w_tc`!
    #     FIX (EXACT 4-WIRE SEQUENCE!!):
    #       1. `p35 = m3 & m5` (wire 1), `q3 = m1 & m2` (wire 2)
    #       2. `w_x = q3 ^ (m3&(1^m1^m2)) ^ (p35&(m1^m2^q3)) ^ (m1&m6)` (wire 3!)
    #       3. `erase_prod(m1, m2, q3)` (frees wire 2!) -> `w_sh` on wire 2!
    #       4. `w_tc = (w_sh ^ ~s) & w_x` on wire 4!
    #       5. Erase `w_sh` (`0 T`, frees wire 2!) -> `q3` on wire 2 -> erase `w_x` (`0 T`, frees wire 3!) ->
    #          `w_u = (m1 & p35) ^ (q3 & ~m3)` on wire 3 -> `xor_prod(m6, w_u, w_tc)` -> `apply_lin(w_tc, mns)` ->
    #          erase `w_u` (`0 T`), erase `q3` (`0 T`), erase `p35` (`0 T`) -> ONLY `w_tc` LIVE!!
    #     AND ON ERASE (`cond = m_tc`, prob 1/2!!):
    #       1. `p35` (0.5), `q3` (0.5), `w_x` (1.5)
    #       2. `pay_prod3(m1, m6, p35, m_tc)` (0.25) + `pay_prod3(q3, ~m3, m6, m_tc)` (0.25)!
    #       3. `erase_prod(q3)` -> `w_sh` (1.0) -> `pay_prod(w_sh^~s, w_x, m_tc)` (0 T!!) ->
    #          `erase w_sh` (0 T) -> `q3` (0.5) -> `erase w_x` (0 T) -> `erase q3, p35` (0 T)!
    #       TOTAL ERASE COST = ONLY `4.50 T`!! TOTAL BUILD COST = `12.00 T`!!
    #       WAIT: `12.0 + 4.5 = 16.5 T` fwd (vs `38 T` in proto_five_4q -> STILL CAN DO BETTER WITHOUT RECOMPUTING `q3`!)
    #     EVEN CHEAPER (ZERO `q3` RECOMPUTE!! -2.5 T!!):
    #       Do `w_u` FIRST while `q3` and `p35` are live -> `w_tc = m6 & w_u` (`4` wires: `p35, q3, w_u, w_tc`) ->
    #       erase `w_u` (`0 T`, frees wire 3!) -> compute `w_x` on wire 3 (`4` wires: `p35, q3, w_x, w_tc`) ->
    #       erase `p35`? Wait: `w_x` needs `p35`! Instead: **COMPUTE `w_sh` FIRST? NO, `w_x` DOES NOT NEED `q3` IF WE USE `k2`? No, `k2` needs `q3`.**
    #       Notice in step 3 above: `q3` was ONLY recomputed once (`1 T` fwd + `0.5 T` erase = `1.5 T` each way = `3 T`).
    #       Let's build it cleanly right now and measure exact audited cost!
    # =========================================================================
    def _build_tc_onto(w_tc_tgt=None):
        _p35 = compute_prod(c, mm[3], mm[5])
        _q3 = compute_prod(c, mm[1], mm[2])
        _wx = compute_prod(c, mm[3], CONST ^ mm[1] ^ mm[2])
        xor_prod(c, wbit(_p35), mm[1] ^ mm[2] ^ wbit(_q3), _wx)
        xor_prod(c, mm[1], mm[6], _wx)
        c.cx(_q3, _wx)
        erase_prod(c, mm[1], mm[2], _q3)  # frees wire!
        # w_sh = (h2^h4^odd) ^ ((h0^h2)&(h1^h2)) ^ ((h012^h4)&(h3^h4))
        _wsh = compute_prod(c, h_list[0] ^ h_list[2], h_list[1] ^ h_list[2])
        xor_prod(c, h012 ^ h_list[4], h_list[3] ^ h_list[4], _wsh)
        apply_lin(c, _wsh, h_list[2] ^ h_list[4] ^ odd)
        # w_tc = (w_sh ^ ~s) & w_x
        if w_tc_tgt is None:
            w_tc = compute_prod(c, wbit(_wsh) ^ mns, wbit(_wx))
        else:
            w_tc = w_tc_tgt
            _ac_mask(c, wbit(_wsh) ^ mns, wbit(_wx), w_tc)
        # Erase _wsh (0 T!):
        msh = c.hmr(_wsh); c.free_([_wsh])
        pay_lin(c, h_list[2] ^ h_list[4] ^ odd, msh)
        pay_prod(c, h_list[0] ^ h_list[2], h_list[1] ^ h_list[2], msh)
        pay_prod(c, h012 ^ h_list[4], h_list[3] ^ h_list[4], msh)
        # Recompute _q3 to erase _wx (0 T!) AND compute _wu!
        _q3 = compute_prod(c, mm[1], mm[2])
        mwx = c.hmr(_wx); c.free_([_wx])
        pay_lin(c, wbit(_q3), mwx)
        pay_prod(c, mm[3], CONST ^ mm[1] ^ mm[2], mwx)
        pay_prod(c, wbit(_p35), mm[1] ^ mm[2] ^ wbit(_q3), mwx)
        pay_prod(c, mm[1], mm[6], mwx)
        # _wu = (m1 & p35) ^ (q3 & ~m3)
        _wu = compute_prod(c, mm[1], wbit(_p35))
        xor_prod(c, wbit(_q3), CONST ^ mm[3], _wu)
        xor_prod(c, mm[6], wbit(_wu), w_tc)
        apply_lin(c, w_tc, mns)
        # Erase _wu, _q3, _p35 (0 T!):
        mwu = c.hmr(_wu); c.free_([_wu])
        pay_prod(c, mm[1], wbit(_p35), mwu)
        pay_prod(c, wbit(_q3), CONST ^ mm[3], mwu)
        erase_prod(c, mm[1], mm[2], _q3)
        erase_prod(c, mm[3], mm[5], _p35)
        return w_tc

    def _erase_tc_hmr(w_tc):
        m = c.hmr(w_tc); c.free_([w_tc])
        pay_lin(c, mns, m)
        rp35 = compute_prod(c, mm[3], mm[5], cond=m)
        rq3 = compute_prod(c, mm[1], mm[2], cond=m)
        # Pay m6 & ((m1&p35) ^ (q3&~m3)) via 2 pay_prod3s (0.50 T * 0.5 = 0.25 T each!)
        c.push_cond(m)
        pay_prod3(c, mm[1], mm[6], wbit(rp35), m)
        pay_prod3(c, wbit(rq3), CONST ^ mm[3], mm[6], m)
        c.pop_cond()
        rwx = compute_prod(c, mm[3], CONST ^ mm[1] ^ mm[2], cond=m)
        c.push_cond(m)
        xor_prod(c, wbit(rp35), mm[1] ^ mm[2] ^ wbit(rq3), rwx)
        xor_prod(c, mm[1], mm[6], rwx)
        c.cx(rq3, rwx)
        c.pop_cond()
        erase_prod(c, mm[1], mm[2], rq3, cond=m)
        rwsh = compute_prod(c, h_list[0] ^ h_list[2], h_list[1] ^ h_list[2], cond=m)
        c.push_cond(m)
        xor_prod(c, h012 ^ h_list[4], h_list[3] ^ h_list[4], rwsh)
        apply_lin(c, rwsh, h_list[2] ^ h_list[4] ^ odd)
        pay_prod(c, wbit(rwsh) ^ mns, wbit(rwx), m)
        c.pop_cond()
        msh = c.hmr(rwsh); c.free_([rwsh])
        c.push_cond(m)
        pay_lin(c, h_list[2] ^ h_list[4] ^ odd, msh)
        pay_prod(c, h_list[0] ^ h_list[2], h_list[1] ^ h_list[2], msh)
        pay_prod(c, h012 ^ h_list[4], h_list[3] ^ h_list[4], msh)
        c.pop_cond()
        rq3 = compute_prod(c, mm[1], mm[2], cond=m)
        mwx = c.hmr(rwx); c.free_([rwx])
        c.push_cond(m)
        pay_lin(c, wbit(rq3), mwx)
        pay_prod(c, mm[3], CONST ^ mm[1] ^ mm[2], mwx)
        pay_prod(c, wbit(rp35), mm[1] ^ mm[2] ^ wbit(rq3), mwx)
        pay_prod(c, mm[1], mm[6], mwx)
        c.pop_cond()
        erase_prod(c, mm[1], mm[2], rq3, cond=m)
        erase_prod(c, mm[3], mm[5], rp35, cond=m)

    j_ct = len(c.ops)
    w_tc = _build_tc_onto()
    bank_ct = c.free[:]
    def undo_ct():
        _erase_tc_hmr(w_tc)
        c.reclaim([w_tc])
    c.install(j_ct, undo_ct, bank_ct)

    src1, t1_w = row_src(1, len(y))
    _add_row_full(c, src1, y, w_tc, mhi, mlo_a, is_last_c1=True)
    untouch(1, t1_w)

    j_et = len(c.ops)
    bank_et = c.free[:]
    _erase_tc_hmr(w_tc)
    def undo_et():
        _build_tc_onto(w_tc_tgt=w_tc)
    c.install(j_et, undo_et, bank_et)

    # Final Clifford fixup: M = 4134, ca = 26 -> eff_M = 4160 = 65 * 64 -> k_add = 1!
    c.flip(L_w)
    c.cx(c0, c1)
    k_add = ((4134 + 26) >> 6) & 3
    if k_add == 1:
        c.cx(c0, c1); c.x(c0)
    elif k_add == 2:
        c.x(c1)
    elif k_add == 3:
        c.x(c0); c.cx(c0, c1)
    return c, y


def test_oct8():
    H_ref = make_h_oct8(6, 5, "oct8_12and", ub=-1, cap=999)
    c, y = build_L6_h5_oct8_12and()
    rev = c.rev(c.ops)
    fwd_t = c.toffolis_exp(c.ops)
    rev_t = c.toffolis_exp(rev)
    tot_t = fwd_t + rev_t
    print(f"Built L6_h5_oct8_12and: peak={c.peak}, free={len(c.free)}, fwd={fwd_t:.3f} rev={rev_t:.3f} TOT={tot_t:.3f} T", flush=True)
    row_tot = 0.0
    for idx_r, r in enumerate(c.rows):
        row_tot += r[6] + r[7]
        print(f"  row {idx_r}: fwd={r[6]:5.2f} rev={r[7]:5.2f} tot={r[6]+r[7]:5.2f} (C_fwd={r[4]}, C_rev={r[5]})", flush=True)
    print(f"  Rows subtotal = {row_tot:.3f} T, Cubic+compress subtotal = {tot_t - row_tot:.3f} T", flush=True)

    p = np.r_[np.arange(-(1 << 19), -(1 << 19) + 16384),
              np.arange(-16384, 16384),
              np.arange((1 << 19) - 16384, 1 << 19)].astype(np.int64)
    s = core.K.Sim(len(p), 35, seed=2027)
    s.set_word(range(20), p)
    s.set_word(range(20, 29), (p * 617 + 37) & 511)
    init = s.q.copy()
    s.run(c.ops)
    obs = s.get_word(y)
    exp = ((p & 63) + H_ref[(p >> 6) + 8192]) & 255
    if not np.array_equal(obs, exp):
        ix = np.flatnonzero(obs != exp)[:8]
        for ii in ix:
            print(f"  MISMATCH P={p[ii]} T={p[ii]>>6} L={p[ii]&63}: obs={obs[ii]} exp={exp[ii]} diff={(obs[ii]-exp[ii])&255}", flush=True)
        raise AssertionError("Forward mismatch!")
    assert np.array_equal(init[6:29], s.q[6:29]) and not s.q[c.free].any()
    print("  FWD EXACT MATCH ON 65536 P!!", flush=True)
    s.run(rev)
    assert np.array_equal(s.q, init) and not s.sign.any(), f"Rev fail! sign={s.sign.sum()}"
    print("  REV EXACT MATCH (0 residual signs)!!", flush=True)
    c.ops.extend(rev)
    tmp_kmx = HERE / "_tmp_L6h5_oct8_12and.kmx"
    tmp_kmx.write_bytes(core.K.kmx_text(c, list(range(29))).encode())
    aud = audit_kmx(tmp_kmx)
    print(f"  AUDIT MATCH: {aud}", flush=True)
    assert abs(aud["expected"] - tot_t) < 1e-9
    tmp_kmx.unlink()


if __name__ == "__main__":
    test_oct8()
