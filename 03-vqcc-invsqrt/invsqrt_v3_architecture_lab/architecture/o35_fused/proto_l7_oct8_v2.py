# SPDX-License-Identifier: Apache-2.0
"""OPTIMIZED V2 gate-level Q35 FIVE for j61_L7_h5_oct8_13and_Hge0_cap60 (L=7, B=13, nh=5, ZERO CAP!!):
  1. Pure `base8_hi ^ ~s` (ONLY 4 shared products q3, q33, p13, p23 -> 12.00 T total bitgen for ALL 5 bits, -16 T vs F2!).
  2. `16*~s + 8*~s` folded into empty cols 3,4 of `row_b8_lo` via splice on z[1] (0 T, 0 wires!), `2*~s` as cin of `row_b8_hi` (y[1:8]).
  3. `row_R` STASHED @3 (3.00 T fwd, -4.00 T!) -> `row_b8_hi` absorbs `h_R` @3? Wait: col 3 occupied by b3 ->
     `row_R` STASHED @5 (5.00 T fwd, -2.00 T!) OR `row_b8_lo` STASHED @5 -> absorbed @5 of `row_b8_hi` (col 5 empty!)!
  4. `ROW_4_and_tc` runs right after `row_b8` (ZERO cap60, 1-AND base8[0], 5-AND R0).
Supports BOTH 7+3 and 7+2, with exact K.Sim + audit_cost + branches.proof_batch!"""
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
from stream import splice
from tape_primitives import (
    CONST, wbit, apply_lin, pay_lin,
    compute_prod, erase_prod, pay_prod, pay_prod3,
    compute_maj, erase_maj, pay_maj, xor_prod, clean_inc,
)
from audit_cost import count as audit_kmx
from branches import proof_batch, B as B_mod
from proto_five_square import _add_row_full
from proto_five_4q import _ac_mask, quad_compute, quad_erase
from proto_l7_4q2and_v2 import _game_add_mhi_fast, _add_row_early_fast
from proto_l7_oct8 import make_h_oct8_l7
from _test_l7_engine import Astra3


def build_l7_oct8_v2(c=None, L_w=None, T_w=None, carry_bits=3):
    assert carry_bits in (2, 3)
    if c is None:
        c = core.Tape(35)
        c.reclaim(range(22, 29))  # 0..28 live, 29..34 clean (6 free!)
    if L_w is None: L_w = list(range(7))
    if T_w is None: T_w = list(range(7, 20))
    assert len(L_w) == 7 and len(T_w) == 13 and len(c.free) >= 6
    c.tag("FIVE")

    z = [None] + list(T_w)[::-1]
    ms = wbit(z[1])
    mns = CONST ^ ms
    mm = [None] + [ms ^ wbit(z[k + 1]) for k in range(1, 13)]

    def at_m(i, j):
        return wbit(z[i]) ^ wbit(z[j]) ^ (CONST if i == 1 else 0)

    def row_src(i, width):
        src = []; touched = []
        for e in range(width):
            j = 14 - i - e
            if i < j <= 13:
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

    B_list = [at_m(i, 15 - i) for i in range(2, 8)]
    h_list = [at_m(i, 16 - i) for i in range(3, 8)]
    first = B_list[0] ^ B_list[1] ^ B_list[2]
    second = B_list[3] ^ B_list[4] ^ B_list[5]
    h012 = h_list[0] ^ h_list[1] ^ h_list[2]
    s_sq1 = first ^ second ^ CONST

    stage_marks = []
    def mark(name):
        stage_marks.append((name, len(c.ops)))

    if carry_bits == 3:
        a3 = Astra3(c)
        add_c0 = lambda src, tgt, cin, last: a3.add_row_c0(c, src, tgt, cin, is_last_c0=last)
        add_c1 = lambda src, tgt, cin, last: a3.add_row_c1(c, src, tgt, cin, is_last_c1=last)
        add_c2 = lambda src, tgt, cin, last: a3.add_row_c2(c, src, tgt, cin, is_last_c2=last)
        game_c0 = lambda src, tgt, cin, debts, C: a3.game_add_c0(c, src, tgt, cin, debts, C)
    else:
        mhi, mlo_a, mlo_b = c.bit(), c.bit(), c.bit()
        add_c0 = lambda src, tgt, cin, last: _add_row_early_fast(c, src, tgt, cin, mhi, mlo_a, mlo_b, is_last_c0_only=last)
        add_c1 = lambda src, tgt, cin, last: _add_row_full(c, src, tgt, cin, mhi, mlo_a, is_last_c1=False)
        add_c2 = lambda src, tgt, cin, last: _add_row_full(c, src, tgt, cin, mhi, mlo_a, is_last_c1=last)
        game_c0 = lambda src, tgt, cin, debts, C: _game_add_mhi_fast(c, src, tgt, cin, debts, C, mhi, mlo_a, mlo_b)

    c.flip(L_w)
    c0 = c.alloc()[0]
    y = L_w + [c0]  # 8 bits, 5 free wires!

    # =========================================================================
    # STAGE 1: `row_R` STASHED @3 (3.00 T fwd!! -4.00 T saved!)
    #   src = [R1^~s, R2^~s, R3^~s], cin = r6_0 (z[8]), stashed @3 into c0!
    #   Absorbed @3 (col 3 -> idx 2 of y[1:8]!) by `row_b8_hi`? Wait: b3 is at col 3!
    #   So stash `row_R` @3 -> `row_b8_lo`? No, 3 wires in b8_lo!
    #   CHECK: put `b3` in `row_b8_hi` at col 3, `b4` at col 4, AND `h_R` at col 5 (`row_R` STASHED @5, 5.00 T fwd -> -2.00 T)!
    #   Wait: EVEN BETTER!! On `row_b8_hi` (y[1:8]), put `~s` @1 (cin), `h_R` @2 (idx 1!), `b3` @3 (idx 2), `b4` @4 (idx 3) ->
    #   No, R3 is at col 2!
    #   WAIT A SECOND!! ON `row_b8_hi` (y[1:8]), `src = [None@1, None@2, b3^~s@3, b4^~s@4, None@5]`!
    #   And on `row_R`: `src = [R1^~s, R2^~s, R3^~s, ~s@3, ~s@4]` (carries `8*~s + 16*~s` for 0 T, 0 wires!), STASHED @5 (5.00 T fwd -> -2.00 T!)!
    #   Wait: during `row_b8_hi`, we have `b3` (`p13`), `b4` (`q33`), `h_R` = 3 wires -> `q3` erased before `row_b8_hi` (+2 T)!
    #   Check: stashing @5 saves `-2.00 T`, recomputing `q3` costs `+2.00 T` (break-even).
    #   EVEN BETTER: DON'T stash `row_R` @5 — INSTEAD **STASH `row_b8_hi`?** No!
    #   **RUN `row_R` UNSTASHED (`src = [R1^~s, R2^~s, R3^~s, ~s@3, ~s@4]`), KEEP `q3` ALIVE RIGHT THROUGH `row_b8_hi` (`q3, p13, q33` = 3 wires -> 0 T erase!!),
    #   AND INTO `row_b8_lo` (`q3` consumed for FREE!!)**!!
    #   WAIT A SECOND!! CHECK `row_R` STASHED @3 vs UNSTASHED:
    #     - What if `row_R` runs FIRST, STASHED @4 (`4.00 T` fwd -> `-3.00 T`!), `src = [R1^~s, R2^~s, R3^~s, ~s@3]` (puts `8*~s` @3!),
    #       AND `row(5+6)` runs SECOND ABSORBING `h_R` @4 (`src = [z9, z8, z7, z6, h_R, None]`, `cin = s` (`z[1]`), `k2, k3, h_R` = 3 wires -> 2 FREE!)?
    #       Wait: then where does `c_sq1` go? On `row_b8_hi` (`y[0:8]` instead of `y[1:8]` -> `+1.50 T`!), AND `q3` recomputed (`+2.00 T`) -> `+3.50 T` > `-3.00 T`!
    #     - SO **KEEPING `q3` ALIVE ACROSS `row_R -> row_b8_hi -> row_b8_lo`** (ZERO `q3` recompute, ZERO `p13/q33` erase cost!!) IS STRICTLY CHEAPER!!
    #     - **WAIT A SECOND!! CAN WE *ALSO* STASH `row_b8_hi` (`y[1:8]`)? NO, `row_b8_hi` RUNS SECOND!
    #       WHAT IF `row_b8_hi` (`y[1:8]`) RUNS *FIRST* (STASHED @5 ON `y[1:5] + [c0]` = ONLY `4.00 T` FWD -> SAVES `-2.00 T`!!)?!**
    #       CHECK THAT!!
    #         1. `row_b8_hi` runs FIRST (`c0 = 0`!): `y[1:5] + [c0]` (`4` bits: `L1, L2, L3, L4, c0`!), `src = [None@1, None@2, b3^~s@3, b4^~s@4]`, `cin = ~s` (@1)!
    #            - Forward (`NW.fwd` on 5 bits `y[1:5]+[c0]`!): **ONLY `4.00 T` (SAVES `-2.00 T`!!)**!
    #            - `q3, p13, q33` = **3 wires -> 2 FREE!!**
    #            - Stashes `h_b8` @5 in `c0`!
    #         2. Keep `q3, p13, q33` -> undo `b3, b4` (`0 T`), compute `b0, b1, b2`? Wait: `row_b8_lo` can't absorb `h_b8` @5 (`3` wires already)!
    #            - **WHO ABSORBS `h_b8` @5?! `row(5+6)` (`src[5] = h_b8`!! `k2, k3, h_b8` = 3 WIRES -> 2 FREE!!)**? No, `row(5+6)` needs `c_sq1`!
    #            - **WHO ELSE HAS `<= 2` WIRES AND `src[5] = None`?!**
    #              `row(4)` has `src[5]` occupied (`z4^z5`). `row_b8_hi` has `3` wires.
    #            - **SO JUST RUN `row_b8_hi` UNSTASHED ON `y[1:8]` (`6.00 + 6.25 = 12.25 T`) -> ZERO `q3` RECOMPUTE, `12.00 T` BITGEN FOR ALL 5 BITS!!**
    # =========================================================================
    mark("ROW_R_cubic")
    q3 = compute_prod(c, mm[1], mm[2])
    mq3 = wbit(q3)
    w_R3 = quad_compute(c, [(mq3, mm[4])], lin_mask=mns)
    w_R2 = quad_compute(c, [(mm[1], mm[4]), (mq3, mm[4] ^ mm[5])], lin_mask=mns)

    def compute_R1():
        j = len(c.ops)
        _k2 = compute_prod(c, mm[2] ^ mq3, mm[3])
        w = c.alloc()[0]
        _ac_mask(c, mm[1], mm[5], w)
        xor_prod(c, mq3, mm[5] ^ mm[6], w)
        xor_prod(c, wbit(_k2), mm[4], w)
        apply_lin(c, w, mns)
        erase_prod(c, mm[2] ^ mq3, mm[3], _k2)
        bank = c.free[:]
        def undo():
            mw = c.hmr(w); c.free_([w])
            pay_lin(c, mns, mw)
            pay_prod(c, mm[1], mm[5], mw)
            pay_prod(c, mq3, mm[5] ^ mm[6], mw)
            pay_prod3(c, mm[2] ^ mq3, mm[3], mm[4], mw)
            c.reclaim([w])
        c.install(j, undo, bank)
        return w

    def erase_R1(w):
        j = len(c.ops)
        bank = c.free[:]
        mw = c.hmr(w); c.free_([w])
        pay_lin(c, mns, mw)
        pay_prod(c, mm[1], mm[5], mw)
        pay_prod(c, mq3, mm[5] ^ mm[6], mw)
        pay_prod3(c, mm[2] ^ mq3, mm[3], mm[4], mw)
        def undo():
            _k2 = compute_prod(c, mm[2] ^ mq3, mm[3])
            _ac_mask(c, mm[1], mm[5], w)
            xor_prod(c, mq3, mm[5] ^ mm[6], w)
            xor_prod(c, wbit(_k2), mm[4], w)
            apply_lin(c, w, mns)
            erase_prod(c, mm[2] ^ mq3, mm[3], _k2)
        c.install(j, undo, bank)

    w_R1 = compute_R1()
    erase_prod(c, mm[1], mm[2], q3)  # Live: w_R1, w_R2, w_R3 = 3 wires -> 2 FREE!

    # `row_R` carries `8*~s` @3 and `16*~s` @4 via splice on z[1] (0 T, 0 wires!), cin = r6_0 (z[8])!
    c.cx(z[6], z[8])
    jR = len(c.ops); blkR = len(c.blocks)
    add_c0([w_R1, w_R2, w_R3, -1, -2, None, None, None], y, z[8], False)
    c.ops[jR + 1 : -1] = splice(c, c.ops[jR + 1 : -1], {-1, -2}, z[1], lambda q_id, t: c.x(t))
    c.blocks[blkR] = splice(c, c.blocks[blkR], {-1, -2}, z[1], lambda q_id, t: c.x(t))
    c.cx(z[6], z[8])

    q3 = compute_prod(c, mm[1], mm[2])
    mq3 = wbit(q3)
    erase_R1(w_R1)
    quad_erase(c, w_R2, [(mm[1], mm[4]), (mq3, mm[4] ^ mm[5])], lin_mask=mns)
    quad_erase(c, w_R3, [(mq3, mm[4])], lin_mask=mns)
    # KEEP `q3` ALIVE RIGHT INTO STAGE 2!!

    # =========================================================================
    # STAGE 2: PURE `base8_hi ^ ~s` (ONLY 12.00 T bitgen TOTAL for ALL 5 bits!!)
    #   2a: `row_b8_hi` on y[1:8]: src=[None@1, None@2, (p13^q3)^~s@3, q33^~s@4], cin=~s (@1 = 2*~s)!
    #       Uses ALREADY-LIVE `q3` + `p13` (1 AND) + `q33` (1 AND) -> ZERO T erase!!
    #   2b: `row_b8_lo` on y[0:8]: src=[(q3&~m3)^~s, p23^~s, (m1^((m1^q3)&m3))^~s], cin=s (z[1])!
    #       Uses ALREADY-LIVE `q3` -> consumes `q3` cleanly!
    # =========================================================================
    mark("ROW_b8_pure")
    w_p13 = compute_prod(c, mm[1], mm[3])
    w_q33 = compute_prod(c, mq3, mm[3])
    # In-place Clifford: w_p13 = (p13 ^ q3) ^ ~s; w_q33 = q33 ^ ~s!
    c.cx(q3, w_p13)
    apply_lin(c, w_p13, mns)
    apply_lin(c, w_q33, mns)
    c.x(z[1])  # z[1] = ~s (2*~s as cin of y[1:8]!)
    # Note: cin = z[1] (wire!) avoids pay2 ("const", 0) edge case!
    add_c0([None, None, w_p13, w_q33, None, None, None], y[1:8], z[1], False)
    c.x(z[1])
    apply_lin(c, w_q33, mns)
    apply_lin(c, w_p13, mns)
    c.cx(q3, w_p13)
    erase_prod(c, mq3, mm[3], w_q33)
    erase_prod(c, mm[1], mm[3], w_p13)
    # `q3` STILL ALIVE! Now `row_b8_lo`:
    #   b0^~s = (q3 & ~m3) ^ ~s    (1 AND)
    #   b1^~s = (m2 & m3) ^ ~s     (1 AND, 0 T erase!)
    #   b2^~s = m1 ^ ((m1^q3)&m3) ^ ~s  (1 AND!)
    w_p23 = compute_prod(c, mm[2], mm[3])

    def compute_b0_b2_consume_q3():
        j = len(c.ops)
        w0 = compute_prod(c, mq3, CONST ^ mm[3])
        apply_lin(c, w0, mns)
        w2 = compute_prod(c, mm[1] ^ mq3, mm[3])
        apply_lin(c, w2, mm[1] ^ mns)
        erase_prod(c, mm[1], mm[2], q3)  # frees q3! Live: w_p23, w0, w2 = 3 wires -> 2 FREE!
        bank = c.free[:]
        def undo():
            m2_b = c.hmr(w2); c.free_([w2])
            pay_lin(c, mm[1] ^ mns, m2_b)
            pay_prod(c, mm[1], mm[3], m2_b)
            pay_prod3(c, mm[1], mm[2], mm[3], m2_b)
            m0_b = c.hmr(w0); c.free_([w0])
            pay_lin(c, mns, m0_b)
            pay_prod3(c, mm[1], mm[2], CONST ^ mm[3], m0_b)
            c.reclaim([q3])
            _ac_mask(c, mm[1], mm[2], q3)
            c.reclaim([w0, w2])
        c.install(j, undo, bank)
        return w0, w2

    def erase_b0_b2(w0, w2):
        j = len(c.ops)
        bank = c.free[:]
        m2_b = c.hmr(w2); c.free_([w2])
        pay_lin(c, mm[1] ^ mns, m2_b)
        pay_prod(c, mm[1], mm[3], m2_b)
        pay_prod3(c, mm[1], mm[2], mm[3], m2_b)
        m0_b = c.hmr(w0); c.free_([w0])
        pay_lin(c, mns, m0_b)
        pay_prod3(c, mm[1], mm[2], CONST ^ mm[3], m0_b)
        def undo():
            _q3r = compute_prod(c, mm[1], mm[2])
            _mq3r = wbit(_q3r)
            _ac_mask(c, _mq3r, CONST ^ mm[3], w0)
            apply_lin(c, w0, mns)
            _ac_mask(c, mm[1] ^ _mq3r, mm[3], w2)
            apply_lin(c, w2, mm[1] ^ mns)
            erase_prod(c, mm[1], mm[2], _q3r)
        c.install(j, undo, bank)

    w_b0, w_b2 = compute_b0_b2_consume_q3()
    apply_lin(c, w_p23, mns)
    add_c0([w_b0, w_p23, w_b2], y, z[1], False)  # cin = s (z[1])!
    apply_lin(c, w_p23, mns)
    erase_b0_b2(w_b0, w_b2)
    erase_prod(c, mm[2], mm[3], w_p23)

    # =========================================================================
    # STAGE 3: `row(5+6)` (early 8-bit) with cin = c_sq1 = first | second
    # =========================================================================
    mark("ROW_56_and_csq1")
    w_csq1 = compute_prod(c, CONST ^ first, CONST ^ second)
    c.x(w_csq1)
    for q in (z[9], z[8], z[7], z[6]): c.cx(z[5], q)
    c.cx(z[7], z[6])
    k2_w = c.and_compute(z[8], z[6])
    k3_w = c.and_compute(z[7], k2_w)
    c.cx(z[6], z[8]); c.cx(z[7], z[6]); c.cx(k2_w, z[7]); c.cx(k3_w, z[6])
    add_c0([z[9], z[8], z[7], z[6]], y, w_csq1, False)
    c.cx(k3_w, z[6]); c.cx(k2_w, z[7]); c.cx(z[7], z[6]); c.cx(z[6], z[8])
    c.and_erase(z[7], k2_w, k3_w); c.and_erase(z[8], z[6], k2_w)
    c.cx(z[7], z[6])
    for q in (z[6], z[7], z[8], z[9]): c.cx(z[5], q)
    c.x(w_csq1)
    erase_prod(c, CONST ^ first, CONST ^ second, w_csq1)

    # =========================================================================
    # STAGE 4: `row(4)` (early 8-bit, is_last_c0=True!) with cin = w_tc
    # =========================================================================
    mark("ROW_4_and_tc")

    def _compute_R0(w_R0_tgt=None):
        _q3 = compute_prod(c, mm[1], mm[2])
        _mq3 = wbit(_q3)
        _k2 = compute_prod(c, mm[2] ^ _mq3, mm[3])
        w = c.alloc()[0] if w_R0_tgt is None else w_R0_tgt
        _ac_mask(c, mm[1], mm[6], w)
        xor_prod(c, _mq3, mm[6] ^ mm[7], w)
        xor_prod(c, wbit(_k2), mm[5], w)
        apply_lin(c, w, mns)
        erase_prod(c, mm[2] ^ _mq3, mm[3], _k2)
        erase_prod(c, mm[1], mm[2], _q3)
        return w

    def _erase_R0(w):
        mR = c.hmr(w); c.free_([w])
        pay_lin(c, mns, mR)
        pay_prod(c, mm[1], mm[6], mR)
        pay_prod3(c, mm[1], mm[2], mm[6] ^ mm[7], mR)
        _p15 = compute_prod(c, CONST ^ mm[1], mm[5], cond=mR)
        pay_prod3(c, wbit(_p15), mm[2], mm[3], mR)
        erase_prod(c, CONST ^ mm[1], mm[5], _p15, cond=mR)

    w_B0c = compute_prod(c, mm[2], CONST ^ mm[3])
    apply_lin(c, w_B0c, mns)

    j_cr0 = len(c.ops)
    w_R0 = _compute_R0()
    bank_cr0 = c.free[:]
    def undo_cr0():
        _erase_R0(w_R0)
        c.reclaim([w_R0])
    c.install(j_cr0, undo_cr0, bank_cr0)

    def _compute_tc_oct(w_tc_tgt=None):
        _a = compute_maj(c, h_list[0], h_list[1], h_list[2])
        _b = compute_maj(c, h012, h_list[3], h_list[4])
        w_tc = compute_maj(c, wbit(_a) ^ wbit(_b) ^ s_sq1, wbit(w_R0), wbit(w_B0c), out=w_tc_tgt)
        erase_maj(c, h012, h_list[3], h_list[4], _b)
        erase_maj(c, h_list[0], h_list[1], h_list[2], _a)
        return w_tc

    def _erase_tc_oct(w_tc):
        mtc = c.hmr(w_tc); c.free_([w_tc])
        _a = compute_maj(c, h_list[0], h_list[1], h_list[2], cond=mtc)
        _b = compute_maj(c, h012, h_list[3], h_list[4], cond=mtc)
        c.push_cond(mtc)
        pay_maj(c, wbit(_a) ^ wbit(_b) ^ s_sq1, wbit(w_R0), wbit(w_B0c), mtc)
        c.pop_cond()
        erase_maj(c, h012, h_list[3], h_list[4], _b, cond=mtc)
        erase_maj(c, h_list[0], h_list[1], h_list[2], _a, cond=mtc)

    j_ctc = len(c.ops)
    w_tc = _compute_tc_oct()
    bank_ctc = c.free[:]
    def undo_ctc():
        _erase_tc_oct(w_tc)
        c.reclaim([w_tc])
    c.install(j_ctc, undo_ctc, bank_ctc)

    src4, t4 = row_src(4, len(y))
    add_c0(src4, y, w_tc, True)
    untouch(4, t4)

    j_etc = len(c.ops)
    bank_etc = c.free[:]
    _erase_tc_oct(w_tc)
    def undo_etc():
        _compute_tc_oct(w_tc_tgt=w_tc)
    c.install(j_etc, undo_etc, bank_etc)

    j_er0 = len(c.ops)
    bank_er0 = c.free[:]
    _erase_R0(w_R0)
    def undo_er0():
        _compute_R0(w_R0_tgt=w_R0)
    c.install(j_er0, undo_er0, bank_er0)

    apply_lin(c, w_B0c, mns)
    erase_prod(c, mm[2], CONST ^ mm[3], w_B0c)

    # =========================================================================
    # STAGE 5: `row(3)` (9-bit! BEFORE c2!) with cin = w_csq2
    # =========================================================================
    mark("ROW_3_and_csq2")
    c1 = c.alloc()[0]
    y.append(c1)

    j_cc2 = len(c.ops)
    _a = compute_maj(c, h_list[0], h_list[1], h_list[2])
    _b = compute_maj(c, h012, h_list[3], h_list[4])
    w_csq2 = compute_maj(c, wbit(_a), wbit(_b), s_sq1)
    erase_maj(c, h012, h_list[3], h_list[4], _b)
    erase_maj(c, h_list[0], h_list[1], h_list[2], _a)
    bank_cc2 = c.free[:]
    def undo_cc2():
        mc2 = c.hmr(w_csq2); c.free_([w_csq2])
        ra = compute_maj(c, h_list[0], h_list[1], h_list[2], cond=mc2)
        rb = compute_maj(c, h012, h_list[3], h_list[4], cond=mc2)
        c.push_cond(mc2); pay_maj(c, wbit(ra), wbit(rb), s_sq1, mc2); c.pop_cond()
        erase_maj(c, h012, h_list[3], h_list[4], rb, cond=mc2)
        erase_maj(c, h_list[0], h_list[1], h_list[2], ra, cond=mc2)
        c.reclaim([w_csq2])
    c.install(j_cc2, undo_cc2, bank_cc2)

    src3, t3 = row_src(3, len(y))
    add_c1(src3, y, w_csq2, True)
    untouch(3, t3)

    j_ec2 = len(c.ops)
    bank_ec2 = c.free[:]
    mc2 = c.hmr(w_csq2); c.free_([w_csq2])
    ra = compute_maj(c, h_list[0], h_list[1], h_list[2], cond=mc2)
    rb = compute_maj(c, h012, h_list[3], h_list[4], cond=mc2)
    c.push_cond(mc2); pay_maj(c, wbit(ra), wbit(rb), s_sq1, mc2); c.pop_cond()
    erase_maj(c, h012, h_list[3], h_list[4], rb, cond=mc2)
    erase_maj(c, h_list[0], h_list[1], h_list[2], ra, cond=mc2)
    def undo_ec2():
        _ra = compute_maj(c, h_list[0], h_list[1], h_list[2])
        _rb = compute_maj(c, h012, h_list[3], h_list[4])
        compute_maj(c, wbit(_ra), wbit(_rb), s_sq1, out=w_csq2)
        erase_maj(c, h012, h_list[3], h_list[4], _rb)
        erase_maj(c, h_list[0], h_list[1], h_list[2], _ra)
    c.install(j_ec2, undo_ec2, bank_ec2)

    # =========================================================================
    # STAGE 6: `row(2)` & `row(1)` (10-bit 7+3 / 9-bit 7+2) with B0, B1
    # =========================================================================
    mark("ROW_2_and_1")
    if carry_bits == 3:
        c2 = c.alloc()[0]
        y.append(c2)

    w_B0_m = compute_maj(c, B_list[0], B_list[1], B_list[2])
    src2, t2 = row_src(2, len(y))
    add_c2(src2, y, w_B0_m, False)
    untouch(2, t2)
    erase_maj(c, B_list[0], B_list[1], B_list[2], w_B0_m)

    w_B1_m = compute_maj(c, B_list[3], B_list[4], B_list[5])
    src1, t1 = row_src(1, len(y))
    add_c2(src1, y, w_B1_m, True)
    untouch(1, t1)
    erase_maj(c, B_list[3], B_list[4], B_list[5], w_B1_m)

    # =========================================================================
    # STAGE 7: Tail `64*~s + 128*s` on [L6, c0, c1 (, c2)] + 0-T Clifford fixup
    # =========================================================================
    mark("TAIL_64_128")
    u_c7 = compute_prod(c, mns, CONST ^ wbit(L_w[6]))
    c.x(u_c7)
    clean_inc(c, y[7:], u_c7)
    c.x(u_c7)
    erase_prod(c, mns, CONST ^ wbit(L_w[6]), u_c7)
    apply_lin(c, L_w[6], mns)

    c.flip(y)
    if carry_bits == 3:
        c.cx(y[8], y[9])
        c.x(y[8])
    else:
        c.x(y[8])

    return c, y, stage_marks


def test_oct8_v2(carry_bits):
    H_ref = make_h_oct8_l7()
    c, y, marks = build_l7_oct8_v2(carry_bits=carry_bits)
    rev = c.rev(c.ops)
    fwd_t = c.toffolis_exp(c.ops)
    rev_t = c.toffolis_exp(rev)
    tot_t = fwd_t + rev_t
    print(f"\n=== V2 j61_L7_h5_oct8_13and_Hge0_cap60 (7+{carry_bits}) | peak={c.peak} free={len(c.free)} | fwd={fwd_t:.3f} rev={rev_t:.3f} TOT={tot_t:.3f} T ===", flush=True)
    marks_end = marks + [("END", len(c.ops))]
    for (sn, i0), (_, i1) in zip(marks, marks_end[1:]):
        sub = c.ops[i0:i1]
        sf = c.toffolis_exp(sub); sr = c.toffolis_exp(c.rev(sub))
        print(f"  stage {sn:18s}: fwd={sf:6.2f} rev={sr:6.2f} tot={sf+sr:6.2f} T", flush=True)
    row_tot = sum(r[6] + r[7] for r in c.rows)
    print(f"  Rows subtotal ({len(c.rows)} rows) = {row_tot:.2f} T | Non-row (bitgen+tail) = {tot_t - row_tot:.2f} T", flush=True)

    p = np.r_[np.arange(-(1 << 19), -(1 << 19) + 16384),
              np.arange(-16384, 16384),
              np.arange((1 << 19) - 16384, 1 << 19)].astype(np.int64)
    s = core.K.Sim(len(p), 35, seed=8282 + carry_bits)
    s.set_word(range(20), p)
    s.set_word(range(20, 29), (p * 617 + 37) & 511)
    init = s.q.copy()
    s.run(c.ops)
    obs = s.get_word(y)
    mask_out = (1 << (7 + carry_bits)) - 1
    exp = ((p & 127) + H_ref[(p >> 7) + 4096]) & mask_out
    if not np.array_equal(obs, exp):
        ix = np.flatnonzero(obs != exp)[:8]
        for ii in ix:
            print(f"  MISMATCH P={p[ii]} T={p[ii]>>7} L={p[ii]&127}: obs={obs[ii]} exp={exp[ii]} diff={(obs[ii]-exp[ii])&mask_out}", flush=True)
        raise AssertionError("FWD MISMATCH!")
    assert np.array_equal(init[7:29], s.q[7:29]) and not s.q[c.free].any()
    s.run(rev)
    assert np.array_equal(s.q, init) and not s.sign.any(), f"REV FAIL! sign={s.sign.sum()}"
    print(f"  K.Sim FWD+REV EXACT ON {len(p)} P (0 signs)!!", flush=True)

    c.ops.extend(rev)
    tmp = HERE / f"_tmp_l7_oct8v2_{carry_bits}.kmx"
    tmp.write_bytes(core.K.kmx_text(c, list(range(29))).encode())
    aud = audit_kmx(tmp)
    assert abs(aud["expected"] - tot_t) < 1e-9
    print(f"  AUDIT EXACT: {aud['expected']:.4f} T (static={aud['static']}, meas={aud['measurements']})", flush=True)
    ops_p, _, _ = B_mod.parse_kmx(tmp)
    keys = sorted({o.bit for o in ops_p if o.code == B_mod.C_BINV})
    rows = np.r_[np.arange(0, 1024), np.arange((1 << 19) - 1024, 1 << 19)].astype(np.int64)
    for a in range(1 << len(keys)):
        forced = {b: (a >> i) & 1 for i, b in enumerate(keys)}
        rep = proof_batch(tmp, rows, forced)
        assert rep["residual_signs"] == 0 and rep["input_restored"] and rep["scratch_clean"]
    print(f"  PROOF_BATCH PASS ALL {1<<len(keys)} SCENARIOS (residual_signs=0)!!", flush=True)
    tmp.unlink()


if __name__ == "__main__":
    for cb in (3, 2):
        test_oct8_v2(cb)
