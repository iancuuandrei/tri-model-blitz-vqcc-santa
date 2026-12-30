# SPDX-License-Identifier: Apache-2.0
"""OPTIMIZED v2 gate-level Q35 FIVE for j61_L7_h5_4q2and_Hge0_cap60 & nocap_ubm1 (7+3 AND 7+2):
  1. Keep w_A0_cap, w_B0_cap LIVE during row(4) (eliminates 3x A0/B0/cap recompute -> -30+ T!).
  2. Share q3 between cap_flag (5.5 T), A0 (3 T), and B0 (4 T: u = m2^((m2^q3)&m4), w_B0=(~m3)&u ^ p13&m5!).
  3. Erase w_A0_cap & w_B0_cap TOGETHER in 5 free wires using BIT_STORE0(mB, mA) (4.25 T cap erase, ZERO nested HMRs -> 100% proof_batch clean!).
  4. Stash row_A @3 (3.00 T fwd, -4.00 T!) -> row_hi4 absorbs h_A @3 (0 cross-term, 0 q33 recompute!)."""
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
from _test_l7_engine import Astra3


def _game_add_mhi_fast(c, src, tgt, cin, debts, C, mhi, mlo_a, mlo_b):
    """Same exact 4-branch early undo as _game_add_mhi_exact, but only 2 INV(mhi) instead of 4 (1000x faster AST!)."""
    src = list(src) + [None] * (len(tgt) - len(src))
    bank = list(c.free)
    # mhi == 1, mlo_b == 1
    c.push_cond(mhi); c.push_cond(mlo_b)
    NW.game_add(c, src, tgt, cin, debts, C, top_phase=mlo_b, branch=False)
    c.pop_cond(); c.pop_cond()
    assert set(c.free) == set(bank); c.free = bank[:]
    # mhi == 1, mlo_b == 0
    c.ops.append(("INV", mlo_b))
    c.push_cond(mhi); c.push_cond(mlo_b)
    NW.game_add(c, src[:-1], tgt[:-1], cin, debts, C, last_debt=debts.get(len(tgt) - 2), branch=False)
    c.pop_cond(); c.pop_cond()
    c.ops.append(("INV", mlo_b))
    assert set(c.free) == set(bank); c.free = bank[:]
    # mhi == 0 (single INV pair around BOTH mlo_a==1 and mlo_a==0!)
    c.ops.append(("INV", mhi))
    c.push_cond(mhi); c.push_cond(mlo_a)
    NW.game_add(c, src, tgt, cin, debts, C, top_phase=mlo_a, branch=False)
    c.pop_cond(); c.pop_cond()
    assert set(c.free) == set(bank); c.free = bank[:]
    c.ops.append(("INV", mlo_a))
    c.push_cond(mhi); c.push_cond(mlo_a)
    NW.game_add(c, src[:-1], tgt[:-1], cin, debts, C, last_debt=debts.get(len(tgt) - 2), branch=False)
    c.pop_cond(); c.pop_cond()
    c.ops.append(("INV", mlo_a))
    c.ops.append(("INV", mhi))
    assert set(c.free) == set(bank); c.free = bank[:]


def _add_row_early_fast(c, src, tgt, cin, mhi, mlo_a, mlo_b, is_last_c0_only=False):
    n = len(tgt)
    src = (list(src) + [None] * n)[:n]
    top = tgt[-1]
    j = len(c.ops)
    debts = NW.fwd(c, src, tgt, cin)
    def undo():
        if is_last_c0_only:
            c.ops.append(("HMR", top, mlo_b))
        c.free_([top])
        if src[-1] is not None:
            c.push_cond(mhi)
            if src[-1] == ONE: c.neg(mlo_b)
            else: c.z(src[-1], mlo_b)
            c.pop_cond()
            c.ops.append(("INV", mhi))
            c.push_cond(mhi)
            if src[-1] == ONE: c.neg(mlo_a)
            else: c.z(src[-1], mlo_a)
            c.pop_cond()
            c.ops.append(("INV", mhi))
        c.flip(tgt[:-1])
        _game_add_mhi_fast(c, src[:-1], tgt, cin, debts, len(c.free), mhi, mlo_a, mlo_b)
        c.flip(tgt[:-1])
        c.reclaim([top])
    c.install(j, undo)
    f = c.ops[j:]
    c.rows.append([c.tags[-1][1], list(tgt), src, cin, len(c.free), len(c.free) + 1,
                   c.toffolis_exp(f), c.toffolis_exp(c.rev(f))])


def build_l7_4q2and_v2(c=None, L_w=None, T_w=None, carry_bits=3, cap60=True):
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
    # STAGE 1: `row_A` STASHED @3 (3.00 T fwd!! -4.00 T saved!)
    #   src = [A1^~s, A2^~s, A3^~s], cin = r6_0 (z[8]), stashed @3 into c0!
    # =========================================================================
    mark("ROW_A_stashed3")
    q3 = compute_prod(c, mm[1], mm[2])
    mq3 = wbit(q3)
    w_A1 = quad_compute(c, [(mm[1], mm[5]), (mq3, mm[5] ^ mm[6])], lin_mask=mns)
    w_A2 = quad_compute(c, [(mm[2], mm[3]), (mm[1], mm[4]), (mq3, mm[3] ^ mm[4] ^ mm[5])], lin_mask=mns)
    w_A3 = quad_compute(c, [(mm[1], mm[3]), (mq3, mm[3] ^ mm[4])], lin_mask=mns)
    erase_prod(c, mm[1], mm[2], q3)  # live: w_A1, w_A2, w_A3 = 3 wires -> 2 FREE!

    stash_A = {3: c.bit(), 4: c.bit(), 5: c.bit(), 6: c.bit()}
    c.cx(z[6], z[8])
    jA = len(c.ops)
    srcA_full = [w_A1, w_A2, w_A3, None, None, None, None, None]
    debtsA = NW.fwd(c, srcA_full[:3] + [None], y[:3] + [c0], z[8])
    for pos, mb in stash_A.items():
        debtsA[pos] = mb
    def undoA():
        c.free_([c0])
        c.flip(y[:-1])
        game_c0(srcA_full[:-1], y, z[8], debtsA, len(c.free))
        c.flip(y[:-1])
        c.reclaim([c0])
    c.install(jA, undoA)
    fA = c.ops[jA:]
    c.rows.append(["FIVE", list(y[:3] + [c0]), srcA_full, z[8], len(c.free), len(c.free) + 1,
                   c.toffolis_exp(fA), c.toffolis_exp(c.rev(fA))])
    c.cx(z[6], z[8])

    q3 = compute_prod(c, mm[1], mm[2])
    mq3 = wbit(q3)
    quad_erase(c, w_A3, [(mm[1], mm[3]), (mq3, mm[3] ^ mm[4])], lin_mask=mns)
    quad_erase(c, w_A2, [(mm[2], mm[3]), (mm[1], mm[4]), (mq3, mm[3] ^ mm[4] ^ mm[5])], lin_mask=mns)
    quad_erase(c, w_A1, [(mm[1], mm[5]), (mq3, mm[5] ^ mm[6])], lin_mask=mns)
    # KEEP `q3` ALIVE! (1 wire -> 4 FREE!)

    # =========================================================================
    # STAGE 2: `row_hi4` (on y[1:8], ABSORBS h_A @3 = idx 2 of y[1:8]!) + `row_B`!
    #   Compute w4 = ~s ^ (q3 & (~s ^ (s & m3))) WITHOUT q33 (2 ANDs!), erase w4 via 1 pay_prod3 (0.50 T!),
    #   KEEP `q3` ALIVE right into `row_B`!
    # =========================================================================
    mark("ROW_hi4_and_B")

    def compute_w4_with_q3():
        j = len(c.ops)
        _sm3 = compute_prod(c, ms, mm[3])
        w = compute_prod(c, mq3, mns ^ wbit(_sm3))
        apply_lin(c, w, mns)
        erase_prod(c, ms, mm[3], _sm3)
        bank = c.free[:]
        def undo():
            mw = c.hmr(w); c.free_([w])
            pay_lin(c, mns, mw)
            pay_prod(c, mq3, mns, mw)
            pay_prod3(c, mq3, ms, mm[3], mw)
            c.reclaim([w])
        c.install(j, undo, bank)
        return w

    def erase_w4_with_q3(w):
        j = len(c.ops)
        bank = c.free[:]
        mw = c.hmr(w); c.free_([w])
        pay_lin(c, mns, mw)
        pay_prod(c, mq3, mns, mw)
        pay_prod3(c, mq3, ms, mm[3], mw)
        def undo():
            _sm3 = compute_prod(c, ms, mm[3])
            _ac_mask(c, mq3, mns ^ wbit(_sm3), w)
            apply_lin(c, w, mns)
            erase_prod(c, ms, mm[3], _sm3)
        c.install(j, undo, bank)

    w4 = compute_w4_with_q3()
    # Live: q3, w4 = 2 wires -> 3 FREE! Swap h_A out of c0 -> live: q3, w4, h_A = 3 wires -> 2 FREE!
    bank_h4 = c.free[:]
    j_h4 = len(c.ops); blk_h4 = len(c.blocks)
    hA = c.alloc()[0]
    c.swap(hA, c0)
    # y[1:8] = [L1, L2, L3, L4, L5, L6, c0] (len=7):
    #   idx 0 = col 1, idx 1 = col 2, idx 2 = col 3 (hA!), idx 3 = col 4 (w4!), idx 4 = col 5 (~s!), idx 5 = col 6, idx 6 = c0
    #   reserved carry positions in y[1:8]: carry into idx 3 = col 4 (stash_A[4]), idx 4 = col 5 (stash_A[5]), idx 5 = col 6 (stash_A[6])!
    res_h4 = {3: stash_A[4], 4: stash_A[5], 5: stash_A[6]}
    if cap60:
        src_h4_fwd = [None, None, hA, w4, -2, None, None]
        src_h4_rev = [None, None, None, w4, -2, None, None]
        cin_h4 = -1
    else:
        c.x(z[1])
        src_h4_fwd = [None, None, hA, w4, z[1], None, None]
        src_h4_rev = [None, None, None, w4, z[1], None, None]
        cin_h4 = ONE
    debts_h4 = NW.fwd(c, src_h4_fwd, y[1:8], cin_h4, reserved=res_h4)
    c.ops.append(("HMR", hA, stash_A[3]))
    c.free_([hA])
    def undo_h4():
        c.free_([c0])
        c.flip(y[1:-1])
        game_c0(src_h4_rev[:-1], y[1:8], cin_h4, debts_h4, len(c.free))
        c.flip(y[1:-1])
        c.reclaim([c0])
    c.install(j_h4, undo_h4, bank_h4)
    if cap60:
        c.ops[j_h4 + 1 : -1] = splice(c, c.ops[j_h4 + 1 : -1], {-1, -2}, z[1], lambda q_id, t: c.x(t))
        c.blocks[blk_h4] = splice(c, c.blocks[blk_h4], {-1, -2}, z[1], lambda q_id, t: c.x(t))
    else:
        c.x(z[1])
    f_h4 = c.ops[j_h4:]
    c.rows.append(["FIVE", list(y[1:8]), src_h4_fwd, cin_h4, len(bank_h4) - 1, len(bank_h4) + 1,
                   c.toffolis_exp(f_h4), c.toffolis_exp(c.rev(f_h4))])

    erase_w4_with_q3(w4)
    # `q3` STILL ALIVE! Now run `row_B`!
    q33 = compute_prod(c, mq3, mm[3])
    mq33 = wbit(q33)

    def compute_B1():
        j = len(c.ops)
        _p34 = compute_prod(c, mm[3], mm[4])
        w = c.alloc()[0]
        _ac_mask(c, mm[2] ^ mq3, mm[4], w)
        xor_prod(c, mm[1], wbit(_p34), w)
        apply_lin(c, w, mq3 ^ mq33 ^ mns)
        erase_prod(c, mm[3], mm[4], _p34)
        bank = c.free[:]
        def undo():
            mw = c.hmr(w); c.free_([w])
            pay_lin(c, mq3 ^ mq33 ^ mns, mw)
            pay_prod(c, mm[2] ^ mq3, mm[4], mw)
            pay_prod3(c, mm[1], mm[3], mm[4], mw)
            c.reclaim([w])
        c.install(j, undo, bank)
        return w

    def erase_B1(w):
        j = len(c.ops)
        bank = c.free[:]
        mw = c.hmr(w); c.free_([w])
        pay_lin(c, mq3 ^ mq33 ^ mns, mw)
        pay_prod(c, mm[2] ^ mq3, mm[4], mw)
        pay_prod3(c, mm[1], mm[3], mm[4], mw)
        def undo():
            _p34 = compute_prod(c, mm[3], mm[4])
            _ac_mask(c, mm[2] ^ mq3, mm[4], w)
            xor_prod(c, mm[1], wbit(_p34), w)
            apply_lin(c, w, mq3 ^ mq33 ^ mns)
            erase_prod(c, mm[3], mm[4], _p34)
        c.install(j, undo, bank)

    w_B1 = compute_B1()
    c.cx(q33, q3)
    apply_lin(c, q33, mns)
    c.x(z[2])
    if not cap60: c.x(z[1])
    add_c0([w_B1, q33, z[2], q3], y, z[1], False)
    if not cap60: c.x(z[1])
    c.x(z[2])
    apply_lin(c, q33, mns)
    c.cx(q33, q3)
    erase_B1(w_B1)
    erase_prod(c, mq3, mm[3], q33)
    erase_prod(c, mm[1], mm[2], q3)

    # =========================================================================
    # STAGE 3: `row(5+6)` (early 8-bit) with cin = c_sq1 = first | second
    # =========================================================================
    mark("ROW_56_and_csq1")
    w_csq1 = compute_prod(c, CONST ^ first, CONST ^ second)
    c.x(w_csq1)
    for q in (z[9], z[8], z[7], z[6]): c.cx(z[5], q)
    c.cx(z[7], z[6])
    k2 = c.and_compute(z[8], z[6])
    k3 = c.and_compute(z[7], k2)
    c.cx(z[6], z[8]); c.cx(z[7], z[6]); c.cx(k2, z[7]); c.cx(k3, z[6])
    add_c0([z[9], z[8], z[7], z[6]], y, w_csq1, False)
    c.cx(k3, z[6]); c.cx(k2, z[7]); c.cx(z[7], z[6]); c.cx(z[6], z[8])
    c.and_erase(z[7], k2, k3); c.and_erase(z[8], z[6], k2)
    c.cx(z[7], z[6])
    for q in (z[6], z[7], z[8], z[9]): c.cx(z[5], q)
    c.x(w_csq1)
    erase_prod(c, CONST ^ first, CONST ^ second, w_csq1)

    # =========================================================================
    # STAGE 4: `row(4)` (early 8-bit, is_last_c0=True!) with cin = w_tc
    #   KEEP w_A0_cap AND w_B0_cap LIVE DURING row(4)!! (3 wires: w_A0, w_B0, w_tc -> 2 FREE!)
    #   - Compute w_A0_cap, w_B0_cap ONCE (sharing q3 across cap_flag, A0, B0!)
    #   - Compute w_tc = maj(a^b^s_sq1, w_A0_cap, w_B0_cap) -> erase b, a (0 T!)
    #   - Run row(4)
    #   - Erase w_tc: recompute a, b under cond=mtc (ONLY 1.00 T!), pay_maj(0 T!), erase b, a!
    #   - Erase w_A0_cap & w_B0_cap TOGETHER in ALL 5 FREE WIRES using BIT_STORE0(mB, mA)!
    #     (ZERO nested local HMRs -> 100% proof_batch clean AND -30+ T cheaper!!)
    # =========================================================================
    mark("ROW_4_and_tc")

    def _compute_A0_B0_pair(w_A0_tgt=None, w_B0_tgt=None):
        """Compute w_A0 = A_cap[0]^~s, w_B0 = B_cap[0]^~s starting with 5 free wires (or 4 + w_B0_tgt)!"""
        if w_A0_tgt is not None:
            # Keep w_A0_tgt at front of c.free so _q3 doesn't pop it before we reclaim it!
            c.free.remove(w_A0_tgt)
            c.free.insert(0, w_A0_tgt)
        _q3 = compute_prod(c, mm[1], mm[2])
        _mq3 = wbit(_q3)
        if w_B0_tgt is None:
            w_B0 = c.alloc()[0]
        else:
            w_B0 = w_B0_tgt
        if cap60:
            # Compute cap_flag = (~s)&q3&m3&m4&m5&m6 into w_B0 using 3 scratch wires (5.5 T)!
            # Free wires right now: 3 (since _q3 and w_B0 allocated)!
            t2 = compute_prod(c, mns, _mq3)            # s1
            t3 = compute_prod(c, wbit(t2), mm[3])      # s2
            mt2 = c.hmr(t2); c.free_([t2])
            pay_prod(c, mns, _mq3, mt2)                # 0.00 T! s1 free!
            t4 = compute_prod(c, wbit(t3), mm[4])      # s1
            t5 = compute_prod(c, wbit(t4), mm[5])      # s3
            compute_prod(c, wbit(t5), mm[6], out=w_B0) # w_B0 = cap_flag!
            erase_prod(c, wbit(t4), mm[5], t5)         # s3 free
            erase_prod(c, wbit(t3), mm[4], t4)         # s1 free
            mt3 = c.hmr(t3); c.free_([t3])
            pay_prod3(c, mns, _mq3, mm[3], mt3)        # 0.50 T! s2 free!
            # Now _q3 and w_B0 live (3 free wires)!
            if w_A0_tgt is None:
                w_A0 = compute_prod(c, wbit(w_B0), mm[7])
            else:
                c.reclaim([w_A0_tgt])
                w_A0 = w_A0_tgt
                compute_prod(c, wbit(w_B0), mm[7], out=w_A0)
        else:
            if w_A0_tgt is None:
                w_A0 = c.alloc()[0]
            else:
                c.reclaim([w_A0_tgt])
                w_A0 = w_A0_tgt
        # Now _q3, w_B0, w_A0 live (2 free wires)!
        # Add A0^~s = (m2&m5) ^ (m1&m6) ^ (q3&(m5^m6^m7)) ^ ~s (3 CCX!)
        apply_lin(c, w_A0, mns)
        xor_prod(c, mm[2], mm[5], w_A0)
        xor_prod(c, mm[1], mm[6], w_A0)
        xor_prod(c, _mq3, mm[5] ^ mm[6] ^ mm[7], w_A0)
        # Add B0^~s = ((~m3) & (m2 ^ ((m2^q3)&m4))) ^ ((m1&m3)&m5) ^ ~s (4 AND/CCX!)
        apply_lin(c, w_B0, mns)
        _u = compute_prod(c, mm[2] ^ _mq3, mm[4])
        apply_lin(c, _u, mm[2])
        xor_prod(c, CONST ^ mm[3], wbit(_u), w_B0)
        apply_lin(c, _u, mm[2])
        erase_prod(c, mm[2] ^ _mq3, mm[4], _u)
        _p13 = compute_prod(c, mm[1], mm[3])
        xor_prod(c, wbit(_p13), mm[5], w_B0)
        erase_prod(c, mm[1], mm[3], _p13)
        erase_prod(c, mm[1], mm[2], _q3)
        return w_A0, w_B0

    def _erase_A0_B0_pair(w_A0, w_B0):
        """Erase w_A0 and w_B0 TOGETHER in ALL 5 FREE WIRES!
        Cost: A0 (0.50 T) + B0 (1.50 T) + cap60 (4.25 T via BIT_STORE0, ZERO nested HMRs!) = 6.25 T (2.00 T nocap)!"""
        mA = c.hmr(w_A0); mB = c.hmr(w_B0)
        c.free_([w_A0, w_B0])  # ALL 5 FREE WIRES!
        # 1. Pay A0^~s under mA (0.50 T)
        pay_lin(c, mns, mA)
        pay_prod(c, mm[2], mm[5], mA)
        pay_prod(c, mm[1], mm[6], mA)
        pay_prod3(c, mm[1], mm[2], mm[5] ^ mm[6] ^ mm[7], mA)
        # 2. Pay B0^~s under mB (1.50 T)
        pay_lin(c, mns, mB)
        pay_prod(c, mm[2], CONST ^ mm[3], mB)
        pay_prod3(c, mm[1], mm[3], mm[5], mB)
        _p14 = compute_prod(c, CONST ^ mm[1], mm[4], cond=mB)
        pay_prod3(c, wbit(_p14), mm[2], CONST ^ mm[3], mB)
        erase_prod(c, CONST ^ mm[1], mm[4], _p14, cond=mB)
        # 3. Pay cap60: mA * cap_flag * m7  AND  mB * cap_flag using BIT_STORE0(mB, mA)!
        if cap60:
            # First under mA (prob 1/2): compute t1..t5 (5 wires!), pay BOTH mA*t5*m6*m7 AND mB*t5*m6!
            t1 = compute_prod(c, mns, mm[1], cond=mA)
            t2 = compute_prod(c, wbit(t1), mm[2], cond=mA)
            t3 = compute_prod(c, wbit(t2), mm[3], cond=mA)
            t4 = compute_prod(c, wbit(t3), mm[4], cond=mA)
            t5 = compute_prod(c, wbit(t4), mm[5], cond=mA)
            pay_prod3(c, wbit(t5), mm[6], mm[7], mA)  # 0.50 T!
            # Pay mB*cap_flag while mA==1! (Need BOTH mA and mB: push_cond(mA) around pay_prod(..., mB)!)
            c.push_cond(mA)
            pay_prod(c, wbit(t5), mm[6], mB)          # 0.00 T!
            c.pop_cond()
            erase_prod(c, wbit(t4), mm[5], t5, cond=mA)
            erase_prod(c, wbit(t3), mm[4], t4, cond=mA)
            erase_prod(c, wbit(t2), mm[3], t3, cond=mA)
            erase_prod(c, wbit(t1), mm[2], t2, cond=mA)
            erase_prod(c, mns, mm[1], t1, cond=mA)
            # Clear mB when mA==1 (now prob(mB) = 1/4)!
            c.bit_store0(mB, mA)
            # Remaining mB & ~mA (prob 1/4): compute t1..t4 (4 wires -> 1.00 T) + pay_prod3(t4, m5, m6, mB) (0.25 T)!
            t1 = compute_prod(c, mns, mm[1], cond=mB)
            t2 = compute_prod(c, wbit(t1), mm[2], cond=mB)
            t3 = compute_prod(c, wbit(t2), mm[3], cond=mB)
            t4 = compute_prod(c, wbit(t3), mm[4], cond=mB)
            pay_prod3(c, wbit(t4), mm[5], mm[6], mB)  # 0.25 T!
            erase_prod(c, wbit(t3), mm[4], t4, cond=mB)
            erase_prod(c, wbit(t2), mm[3], t3, cond=mB)
            erase_prod(c, wbit(t1), mm[2], t2, cond=mB)
            erase_prod(c, mns, mm[1], t1, cond=mB)

    # Install compute (w_A0, w_B0) with custom erase undo!
    j_cab = len(c.ops)
    w_A0, w_B0 = _compute_A0_B0_pair()
    bank_cab = c.free[:]
    def undo_cab():
        _erase_A0_B0_pair(w_A0, w_B0)
        c.reclaim([w_A0, w_B0])
    c.install(j_cab, undo_cab, bank_cab)

    # Compute w_tc = maj(a^b^s_sq1, w_A0, w_B0) using 3 free wires (w_A0, w_B0 live!):
    #   a (1), b (2), w_tc (3) -> erase b, a (0 T)!
    def _compute_tc_from_AB(w_tc_tgt=None):
        _a = compute_maj(c, h_list[0], h_list[1], h_list[2])
        _b = compute_maj(c, h012, h_list[3], h_list[4])
        w_tc = compute_maj(c, wbit(_a) ^ wbit(_b) ^ s_sq1, wbit(w_A0), wbit(w_B0), out=w_tc_tgt)
        erase_maj(c, h012, h_list[3], h_list[4], _b)
        erase_maj(c, h_list[0], h_list[1], h_list[2], _a)
        return w_tc

    def _erase_tc_from_AB(w_tc):
        mtc = c.hmr(w_tc); c.free_([w_tc])
        _a = compute_maj(c, h_list[0], h_list[1], h_list[2], cond=mtc)
        _b = compute_maj(c, h012, h_list[3], h_list[4], cond=mtc)
        c.push_cond(mtc)
        pay_maj(c, wbit(_a) ^ wbit(_b) ^ s_sq1, wbit(w_A0), wbit(w_B0), mtc)
        c.pop_cond()
        erase_maj(c, h012, h_list[3], h_list[4], _b, cond=mtc)
        erase_maj(c, h_list[0], h_list[1], h_list[2], _a, cond=mtc)

    j_ctc = len(c.ops)
    w_tc = _compute_tc_from_AB()
    bank_ctc = c.free[:]
    def undo_ctc():
        _erase_tc_from_AB(w_tc)
        c.reclaim([w_tc])
    c.install(j_ctc, undo_ctc, bank_ctc)

    # Run `row(4)` (early 8-bit, is_last_c0=True!, w_A0, w_B0, w_tc = 3 wires -> 2 FREE!)
    src4, t4 = row_src(4, len(y))
    add_c0(src4, y, w_tc, True)
    untouch(4, t4)

    # Erase w_tc (ONLY 1.00 T! ZERO A0/B0/cap recompute!)
    j_etc = len(c.ops)
    bank_etc = c.free[:]
    _erase_tc_from_AB(w_tc)
    def undo_etc():
        _compute_tc_from_AB(w_tc_tgt=w_tc)
    c.install(j_etc, undo_etc, bank_etc)

    # Erase (w_A0, w_B0) TOGETHER in ALL 5 FREE WIRES!
    j_eab = len(c.ops)
    _erase_A0_B0_pair(w_A0, w_B0)
    def undo_eab():
        # At entry to undo_eab, ALL 5 wires (including w_A0 and w_B0) are in c.free!
        # Reclaim w_B0 first (leaving 4 free wires including w_A0 for cap_flag's t5!), then _compute_A0_B0_pair reclaims w_A0!
        c.reclaim([w_B0])
        _compute_A0_B0_pair(w_A0_tgt=w_A0, w_B0_tgt=w_B0)
    c.install(j_eab, undo_eab)

    # =========================================================================
    # STAGE 5: `row(3)` (9-bit! BEFORE c2!) with cin = w_csq2 = maj(a, b, s_sq1)
    # =========================================================================
    mark("ROW_3_and_csq2")
    c1 = c.alloc()[0]
    y.append(c1)  # 4 free wires!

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


def test_variant(carry_bits, cap60):
    nm = f"j61_L7_h5_4q2and_{'Hge0_cap60' if cap60 else 'nocap_ubm1'}"
    H_ref = np.load(CURVE / f"H_{nm}.npy")
    c, y, marks = build_l7_4q2and_v2(carry_bits=carry_bits, cap60=cap60)
    rev = c.rev(c.ops)
    fwd_t = c.toffolis_exp(c.ops)
    rev_t = c.toffolis_exp(rev)
    tot_t = fwd_t + rev_t
    print(f"\n=== V2 {nm} (7+{carry_bits}) | peak={c.peak} free={len(c.free)} | fwd={fwd_t:.3f} rev={rev_t:.3f} TOT={tot_t:.3f} T ===", flush=True)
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
    s = core.K.Sim(len(p), 35, seed=5150 + 10 * carry_bits + int(cap60))
    s.set_word(range(20), p)
    s.set_word(range(20, 29), (p * 617 + 37) & 511)
    init = s.q.copy()
    s.run(c.ops)
    obs = s.get_word(y)
    mask_out = (1 << (7 + carry_bits)) - 1
    exp = ((p & 127) + H_ref[(p >> 7) + 4096]) & mask_out
    assert np.array_equal(obs, exp), "FWD MISMATCH!"
    assert np.array_equal(init[7:29], s.q[7:29]) and not s.q[c.free].any()
    s.run(rev)
    assert np.array_equal(s.q, init) and not s.sign.any(), f"REV FAIL! sign={s.sign.sum()}"
    print(f"  K.Sim FWD+REV EXACT ON {len(p)} P (0 signs)!!", flush=True)

    c.ops.extend(rev)
    tmp = HERE / f"_tmp_l7_4qv2_{carry_bits}_{int(cap60)}.kmx"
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
    for cap60 in (True, False):
        for cb in (3, 2):
            test_variant(cb, cap60)
