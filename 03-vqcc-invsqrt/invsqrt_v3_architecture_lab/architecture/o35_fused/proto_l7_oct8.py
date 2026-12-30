# SPDX-License-Identifier: Apache-2.0
"""Complete gate-level Q35 FIVE for j61_L7_h5_oct8_13and_Hge0_cap60 (L=7, B=13, nh=5, ZERO CAP!!, BUD=155.036 T, lift_7_3 PASS(0)!).
Supports BOTH 7+3 (carry_bits=3) AND 7+2 (carry_bits=2), with exact K.Sim + audit_cost + branches.proof_batch!"""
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
from screen_v2 import z_bits
from explore_sweet_spots import folded_square_partial_h
from proto_five_square import _add_row_full
from proto_five_4q import _ac_mask, quad_compute, quad_erase
from proto_l7_4q2and_v2 import _game_add_mhi_fast, _add_row_early_fast
from _test_l7_engine import Astra3


def make_h_oct8_l7():
    B = 13; half = 1 << 12
    tg = np.arange(-half, half, dtype=np.int64)
    Zg = z_bits(tg, B)
    sq5, _, _, _ = folded_square_partial_h(Zg, B, 13, 5, max_i=7)
    s = Zg[1]; sgn = 1 - 2 * s
    m = [None] + [1 - (s ^ Zg[k + 1]) for k in range(1, 13)]
    base8 = np.array([0, 0, 1, 4, 8, 16, 27, 44], dtype=np.int64)
    H3 = (m[1] << 2) | (m[2] << 1) | m[3]
    q3 = m[1] & m[2]; q2 = m[1] & (1 - m[2]); k2 = (1 - m[1]) & m[2] & m[3]
    R = q3 * (8*m[4] + 4*m[5] + 2*m[6] + m[7]) + q2 * (4*m[4] + 2*m[5] + m[6]) + k2 * (2*m[4] + m[5])
    mag = base8[H3] + R
    assert mag.max() == 59 <= 60  # ZERO CAP!
    return ((sq5 + sgn * mag + 1) & ~1) >> 1


def build_l7_oct8(c=None, L_w=None, T_w=None, carry_bits=3):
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
    # STAGE 1: `row_R` STASHED @5 (5.00 T fwd -> -2.00 T!)
    #   src = [R1^~s, R2^~s, R3^~s], cin = r6_0 (z[8]), stashed @5 into c0!
    # =========================================================================
    mark("ROW_R_stashed5")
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

    stash_R = {5: c.bit(), 6: c.bit()}
    c.cx(z[6], z[8])
    jR = len(c.ops)
    srcR_full = [w_R1, w_R2, w_R3, None, None, None, None, None]
    debtsR = NW.fwd(c, srcR_full[:5] + [None], y[:5] + [c0], z[8])
    for pos, mb in stash_R.items():
        debtsR[pos] = mb
    def undoR():
        c.free_([c0])
        c.flip(y[:-1])
        game_c0(srcR_full[:-1], y, z[8], debtsR, len(c.free))
        c.flip(y[:-1])
        c.reclaim([c0])
    c.install(jR, undoR)
    fR = c.ops[jR:]
    c.rows.append(["FIVE", list(y[:5] + [c0]), srcR_full, z[8], len(c.free), len(c.free) + 1,
                   c.toffolis_exp(fR), c.toffolis_exp(c.rev(fR))])
    c.cx(z[6], z[8])

    q3 = compute_prod(c, mm[1], mm[2])
    mq3 = wbit(q3)
    erase_R1(w_R1)
    quad_erase(c, w_R2, [(mm[1], mm[4]), (mq3, mm[4] ^ mm[5])], lin_mask=mns)
    quad_erase(c, w_R3, [(mq3, mm[4])], lin_mask=mns)
    # KEEP `q3` ALIVE! (1 wire -> 4 FREE!)

    # =========================================================================
    # STAGE 2: `row_F2_hi` (on y[3:8], ONLY 5 BITS! Absorbs h_R @5 = idx 2 of y[3:8]!) + `row_F2_lo`!
    #   F2_3 = ~s ^ q3 ^ (m1 & ~s) ^ (m3 & ((m1&s) ^ (m2&~s)))
    #   F2_4 = ~s ^ (q3 & ~s) ^ (q3 & m3 & s)
    #   Compute F2_3, F2_4 using live q3 -> erase q3 (0 T!) ->
    #   Run row_F2_hi on y[3:8] absorbing h_R @5 (`F2_3, F2_4, h_R` = 3 wires -> 2 FREE!) ->
    #   Recompute q3 -> erase F2_4 (0.50 T via pay_prod3!), erase F2_3 (1.00 T via 2 pay_prod3s!),
    #   KEEP `q3` ALIVE right into `row_F2_lo`!
    # =========================================================================
    mark("ROW_F2_hi_and_lo")

    def compute_F2_hi_with_q3():
        """Compute w_F3, w_F4 with q3 live (4 free wires!)."""
        j = len(c.ops)
        # Share ms1 = m1 & s and ms2 = m2 & ~s!
        _ms1 = compute_prod(c, mm[1], ms)
        _ms2 = compute_prod(c, mm[2], mns)
        w3 = compute_prod(c, mm[3], wbit(_ms1) ^ wbit(_ms2))
        xor_prod(c, mm[1], mns, w3)
        apply_lin(c, w3, mns ^ mq3)
        # F2_4 = ~s ^ (q3 & ~s) ^ (q3 & m3 & s): compute _sm3 = s & m3 into freed _ms2!
        erase_prod(c, mm[2], mns, _ms2)
        erase_prod(c, mm[1], ms, _ms1)
        _sm3 = compute_prod(c, ms, mm[3])
        w4 = compute_prod(c, mq3, mns ^ wbit(_sm3))
        apply_lin(c, w4, mns)
        erase_prod(c, ms, mm[3], _sm3)
        bank = c.free[:]
        def undo():
            m4 = c.hmr(w4); c.free_([w4])
            pay_lin(c, mns, m4)
            pay_prod(c, mq3, mns, m4)
            pay_prod3(c, mq3, ms, mm[3], m4)
            m3_b = c.hmr(w3); c.free_([w3])
            pay_lin(c, mns ^ mq3, m3_b)
            pay_prod(c, mm[1], mns, m3_b)
            pay_prod3(c, mm[1], mm[3], ms, m3_b)
            pay_prod3(c, mm[2], mm[3], mns, m3_b)
            c.reclaim([w3, w4])
        c.install(j, undo, bank)
        return w3, w4

    def erase_F2_hi_with_q3(w3, w4):
        j = len(c.ops)
        bank = c.free[:]
        m4 = c.hmr(w4); c.free_([w4])
        pay_lin(c, mns, m4)
        pay_prod(c, mq3, mns, m4)
        pay_prod3(c, mq3, ms, mm[3], m4)
        m3_b = c.hmr(w3); c.free_([w3])
        pay_lin(c, mns ^ mq3, m3_b)
        pay_prod(c, mm[1], mns, m3_b)
        pay_prod3(c, mm[1], mm[3], ms, m3_b)
        pay_prod3(c, mm[2], mm[3], mns, m3_b)
        def undo():
            _ms1 = compute_prod(c, mm[1], ms)
            _ms2 = compute_prod(c, mm[2], mns)
            _ac_mask(c, mm[3], wbit(_ms1) ^ wbit(_ms2), w3)
            xor_prod(c, mm[1], mns, w3)
            apply_lin(c, w3, mns ^ mq3)
            erase_prod(c, mm[2], mns, _ms2)
            erase_prod(c, mm[1], ms, _ms1)
            _sm3 = compute_prod(c, ms, mm[3])
            _ac_mask(c, mq3, mns ^ wbit(_sm3), w4)
            apply_lin(c, w4, mns)
            erase_prod(c, ms, mm[3], _sm3)
        c.install(j, undo, bank)

    w_F3, w_F4 = compute_F2_hi_with_q3()
    erase_prod(c, mm[1], mm[2], q3)  # Live: w_F3, w_F4 = 2 wires -> 3 FREE!

    # Run `row_F2_hi` on y[3:8] (5 bits: [L3, L4, L5, L6, c0]), ABSORBING h_R @5 (= idx 2 of y[3:8]!)
    bank_fhi = c.free[:]
    j_fhi = len(c.ops)
    hR = c.alloc()[0]
    c.swap(hR, c0)
    # y[3:8]: idx 0 = col 3 (w_F3), idx 1 = col 4 (w_F4), idx 2 = col 5 (hR), idx 3 = col 6, idx 4 = c0
    # reserved carry into idx 3 (col 6) = stash_R[6]!
    src_fhi_fwd = [w_F3, w_F4, hR, None, None]
    src_fhi_rev = [w_F3, w_F4, None, None, None]
    debts_fhi = NW.fwd(c, src_fhi_fwd, y[3:8], None, reserved={3: stash_R[6]})
    c.ops.append(("HMR", hR, stash_R[5]))
    c.free_([hR])
    def undo_fhi():
        c.free_([c0])
        c.flip(y[3:-1])
        game_c0(src_fhi_rev[:-1], y[3:8], None, debts_fhi, len(c.free))
        c.flip(y[3:-1])
        c.reclaim([c0])
    c.install(j_fhi, undo_fhi, bank_fhi)
    f_fhi = c.ops[j_fhi:]
    c.rows.append(["FIVE", list(y[3:8]), src_fhi_fwd, None, len(bank_fhi) - 1, len(bank_fhi) + 1,
                   c.toffolis_exp(f_fhi), c.toffolis_exp(c.rev(f_fhi))])

    q3 = compute_prod(c, mm[1], mm[2])
    mq3 = wbit(q3)
    erase_F2_hi_with_q3(w_F3, w_F4)
    # KEEP `q3` ALIVE right into `row_F2_lo`!

    # `row_F2_lo` (early 8-bit):
    #   F2_0 = (q3 ^ q33) ^ ~s   (compute q33 = q3 & m3, cx(q33, q3), apply ~s -> wire q3 holds F2_0!)
    #   F2_1 = p23 = m2 & m3     (1 AND!)
    #   F2_2 = m1 ^ p13 ^ q33 ^ (p23 & ~s) = m1 ^ (m1&m3) ^ q33 ^ (p23 & ~s) ->
    #     compute w_F2 = m1 ^ q33 ^ (m1&m3) ^ (p23 & ~s) (2 ANDs, 0 T erase while q33, p23 live? Wait:
    #     erase q33 BEFORE row_F2_lo -> live = `q3 (F2_0), p23 (F2_1), w_F2` = 3 wires -> 2 FREE!!
    #     Erase w_F2 via pay_prod(m1, m3) + pay_prod(p23, ~s) + pay_prod3(m1, m2, m3) = ONLY 0.50 T!!
    #     Erase q3 (F2_0 = (q3^q33)^~s) via pay_prod(m1, m2) + pay_prod3(m1, m2, m3) = ONLY 0.50 T!!
    #     Erase p23 via and_erase = 0.00 T!!)
    w_p23 = compute_prod(c, mm[2], mm[3])
    mp23 = wbit(w_p23)

    def compute_F0_F2_and_consume_q3():
        """Given live q3 and w_p23: transform q3 -> F2_0 = (q3^q33)^~s and allocate w_F2 = F2_2!"""
        j = len(c.ops)
        _q33 = compute_prod(c, mq3, mm[3])
        c.cx(_q33, q3)
        apply_lin(c, q3, mns)
        w2 = c.alloc()[0]
        _ac_mask(c, mm[1], mm[3], w2)
        xor_prod(c, mp23, mns, w2)
        c.cx(_q33, w2)
        apply_lin(c, w2, mm[1])
        erase_prod(c, mq3 ^ wbit(_q33) ^ mns, mm[3], _q33)  # WAIT: q3 was modified! Undo cx before erase!
        raise RuntimeError("See clean order below")

    # Clean order (don't modify q3 until _q33 is erased — just compute w_F2 FIRST, then _q33 -> q3? No, erase _q33 needs unmodified q3!):
    # Even simpler: keep `_q33` unmodified? Can't! Just compute `w_F0 = (q3 & ~m3) ^ ~s` into `q3`?
    # Look! `q3 ^ q33 = q3 & ~m3`! We don't need `_q33` at all if we allocate `w_F0 = (q3 & ~m3)^~s` (1 AND) and erase `q3` (0 T)!
    # Check:
    #   1. `w_F0 = compute_prod(mq3, CONST ^ mm[3]); apply_lin(w_F0, mns)`  (1 AND! 0 T erase if q3 live, OR 0.50 T pay_prod3(m1,m2,~m3)!)
    #   2. `w_F2 = m1 ^ (m1&m3) ^ (q3&m3) ^ (p23&~s)` = `m1 ^ ((m1^q3)&m3) ^ (p23&~s)` (ONLY 2 ANDs!! NO _q33 NEEDED AT ALL!!)
    #   3. Erase `q3` (`0.00 T`!!) -> Live: `w_F0, w_p23, w_F2` = 3 WIRES -> 2 FREE!!
    #   4. Run `row_F2_lo` (`src = [w_F0, w_p23, w_F2]`, `cin = z[1]` (`s`)!)
    #   5. Recompute `q3` (`1 T`)? NO! Erase `w_F2` via `pay_prod(m1,m3)` + `pay_prod(p23,~s)` + `pay_prod3(m1,m2,m3)` (`0.50 T`!),
    #      erase `w_F0` via `pay_prod3(m1,m2,~m3)` (`0.50 T`!), erase `w_p23` (`0.00 T`!) ->
    #      **ONLY 1.00 T ERASE TOTAL, ZERO q3 RECOMPUTE, ONLY 3 ANDs COMPUTE (`w_F0, w_F2`)!!**
    def compute_F0_F2():
        j = len(c.ops)
        w0 = compute_prod(c, mq3, CONST ^ mm[3])
        apply_lin(c, w0, mns)
        w2 = c.alloc()[0]
        _ac_mask(c, mm[1] ^ mq3, mm[3], w2)
        xor_prod(c, mp23, mns, w2)
        apply_lin(c, w2, mm[1])
        erase_prod(c, mm[1], mm[2], q3)  # frees q3 -> live: w_p23, w0, w2 = 3 wires -> 2 FREE!
        bank = c.free[:]
        def undo():
            # Reverse: w0, w2 live, q3 NOT live -> free w0, w2 and restore q3!
            m2_b = c.hmr(w2); c.free_([w2])
            pay_lin(c, mm[1], m2_b)
            pay_prod(c, mm[1], mm[3], m2_b)
            pay_prod(c, mp23, mns, m2_b)
            pay_prod3(c, mm[1], mm[2], mm[3], m2_b)
            m0_b = c.hmr(w0); c.free_([w0])
            pay_lin(c, mns, m0_b)
            pay_prod3(c, mm[1], mm[2], CONST ^ mm[3], m0_b)
            c.reclaim([q3])
            _ac_mask(c, mm[1], mm[2], q3)
            c.reclaim([w0, w2])
        c.install(j, undo, bank)
        return w0, w2

    def erase_F0_F2(w0, w2):
        j = len(c.ops)
        bank = c.free[:]
        m2_b = c.hmr(w2); c.free_([w2])
        pay_lin(c, mm[1], m2_b)
        pay_prod(c, mm[1], mm[3], m2_b)
        pay_prod(c, mp23, mns, m2_b)
        pay_prod3(c, mm[1], mm[2], mm[3], m2_b)
        m0_b = c.hmr(w0); c.free_([w0])
        pay_lin(c, mns, m0_b)
        pay_prod3(c, mm[1], mm[2], CONST ^ mm[3], m0_b)
        def undo():
            _q3_r = compute_prod(c, mm[1], mm[2])
            _mq3_r = wbit(_q3_r)
            _ac_mask(c, _mq3_r, CONST ^ mm[3], w0)
            apply_lin(c, w0, mns)
            _ac_mask(c, mm[1] ^ _mq3_r, mm[3], w2)
            xor_prod(c, mp23, mns, w2)
            apply_lin(c, w2, mm[1])
            erase_prod(c, mm[1], mm[2], _q3_r)
        c.install(j, undo, bank)

    w_F0, w_F2 = compute_F0_F2()
    add_c0([w_F0, w_p23, w_F2], y, z[1], False)  # cin = s (z[1])!
    erase_F0_F2(w_F0, w_F2)
    erase_prod(c, mm[2], mm[3], w_p23)

    # =========================================================================
    # STAGE 3: `row(5+6)` (early 8-bit) with src[5] = ~s (32*~s!) and cin = c_sq1 = first | second!
    # =========================================================================
    mark("ROW_56_and_csq1")
    w_csq1 = compute_prod(c, CONST ^ first, CONST ^ second)
    c.x(w_csq1)
    for q in (z[9], z[8], z[7], z[6]): c.cx(z[5], q)
    c.cx(z[7], z[6])
    k2_w = c.and_compute(z[8], z[6])
    k3_w = c.and_compute(z[7], k2_w)
    c.cx(z[6], z[8]); c.cx(z[7], z[6]); c.cx(k2_w, z[7]); c.cx(k3_w, z[6])
    c.x(z[1])  # z[1] = ~s (32*~s at col 5!)
    add_c0([z[9], z[8], z[7], z[6], None, z[1]], y, w_csq1, False)
    c.x(z[1])
    c.cx(k3_w, z[6]); c.cx(k2_w, z[7]); c.cx(z[7], z[6]); c.cx(z[6], z[8])
    c.and_erase(z[7], k2_w, k3_w); c.and_erase(z[8], z[6], k2_w)
    c.cx(z[7], z[6])
    for q in (z[6], z[7], z[8], z[9]): c.cx(z[5], q)
    c.x(w_csq1)
    erase_prod(c, CONST ^ first, CONST ^ second, w_csq1)

    # =========================================================================
    # STAGE 4: `row(4)` (early 8-bit, is_last_c0=True!) with cin = w_tc!
    #   ZERO CAP!! base8[0] = m2 & ~m3 (1 AND, 0 T erase!!), R0 = (m1&m6) ^ (q3&(m6^m7)) ^ (k2&m5) (5 ANDs, 1.5 T erase!!)!
    # =========================================================================
    mark("ROW_4_and_tc")

    def _compute_R0_B0c(w_R0_tgt=None):
        """Compute w_R0 = R0^~s (5 ANDs, 1.50 T erase!). Note w_B0c = (m2&~m3)^~s is just 1 AND + 0 T erase!"""
        _q3 = compute_prod(c, mm[1], mm[2])
        _mq3 = wbit(_q3)
        _k2 = compute_prod(c, mm[2] ^ _mq3, mm[3])
        if w_R0_tgt is None:
            w = c.alloc()[0]
        else:
            w = w_R0_tgt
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
        # Pay k2 & m5 = (~m1) & m2 & m3 & m5:
        _p15 = compute_prod(c, CONST ^ mm[1], mm[5], cond=mR)
        pay_prod3(c, wbit(_p15), mm[2], mm[3], mR)
        erase_prod(c, CONST ^ mm[1], mm[5], _p15, cond=mR)

    w_B0c = compute_prod(c, mm[2], CONST ^ mm[3])
    apply_lin(c, w_B0c, mns)

    j_cr0 = len(c.ops)
    w_R0 = _compute_R0_B0c()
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
        _compute_R0_B0c(w_R0_tgt=w_R0)
    c.install(j_er0, undo_er0, bank_er0)

    apply_lin(c, w_B0c, mns)
    erase_prod(c, mm[2], CONST ^ mm[3], w_B0c)

    # =========================================================================
    # STAGE 5: `row(3)` (9-bit! BEFORE c2!) with cin = w_csq2 = maj(a, b, s_sq1)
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


def test_oct8(carry_bits):
    H_ref = make_h_oct8_l7()
    c, y, marks = build_l7_oct8(carry_bits=carry_bits)
    rev = c.rev(c.ops)
    fwd_t = c.toffolis_exp(c.ops)
    rev_t = c.toffolis_exp(rev)
    tot_t = fwd_t + rev_t
    print(f"\n=== j61_L7_h5_oct8_13and_Hge0_cap60 (7+{carry_bits}) | peak={c.peak} free={len(c.free)} | fwd={fwd_t:.3f} rev={rev_t:.3f} TOT={tot_t:.3f} T ===", flush=True)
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
    s = core.K.Sim(len(p), 35, seed=8080 + carry_bits)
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
    tmp = HERE / f"_tmp_l7_oct8_{carry_bits}.kmx"
    tmp.write_bytes(core.K.kmx_text(c, list(range(29))).encode())
    aud = audit_kmx(tmp)
    assert abs(aud["expected"] - tot_t) < 1e-9, f"Audit mismatch {aud['expected']} vs {tot_t}"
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
        test_oct8(cb)
