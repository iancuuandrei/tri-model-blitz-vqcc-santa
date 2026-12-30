# SPDX-License-Identifier: Apache-2.0
"""Final-grade optimized Q35 FIVE prototypes for ALL L=7 champions (7+3 AND 7+2):
  1. j61_L7_h5_4q2and_Hge0_cap60  (PRIMARY coordinator target: matches o35_curve/H_j61_L7_h5_4q2and_Hge0_cap60.npy!)
  2. j61_L7_h5_oct8_13and_Hge0_cap60 (ZERO-CAP L=7 H>=0 champion: BUD=155.036 T, lift_7_3 PASS(0)!)
  3. j61_L7_h5_4q2and_nocap_ubm1 (ZERO-CAP L=7 ub=-1: matches o35_curve/H_j61_L7_h5_4q2and_nocap_ubm1.npy!)
Applies EVERY discovered optimization:
  - Sharing q3 & q33 across ROW_B -> ROW_4_and_tc (saves -5.00 T on 4q2and_Hge0_cap60!)
  - Sharing q3 across ROW_R -> ROW_b8_hi -> ROW_4_and_tc + stashing row_R @5 -> row_b8_hi absorbs h_R @5 using b3=m1&(m2^m3) (saves -6+ T on oct8_13and!)
  - Clean 0-nested-HMR BIT_STORE0 cap60 erase (4.25 T)
  - 2-INV _game_add_mhi_fast (1000x faster AST!) + Astra3 with CREDIT/HMR hoisting!"""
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


def build_4q2and_v3(c=None, L_w=None, T_w=None, carry_bits=3, cap60=True):
    """V3 optimized wire-agnostic Q35 FIVE for j61_L7_h5_4q2and_{Hge0_cap60 | nocap_ubm1}.
    Key V3 improvement: runs ROW_4_and_tc immediately after ROW_B while q3 & q33 are STILL LIVE,
    saving -5.00 T on cap60 (-2.00 T q3 + -3.00 T cap_flag)! Also fixes nocap rev z[1] flip."""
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
    # STAGE 1: `row_A` STASHED @3 (3.00 T fwd!)
    # =========================================================================
    mark("ROW_A_stashed3")
    q3 = compute_prod(c, mm[1], mm[2])
    mq3 = wbit(q3)
    w_A1 = quad_compute(c, [(mm[1], mm[5]), (mq3, mm[5] ^ mm[6])], lin_mask=mns)
    w_A2 = quad_compute(c, [(mm[2], mm[3]), (mm[1], mm[4]), (mq3, mm[3] ^ mm[4] ^ mm[5])], lin_mask=mns)
    w_A3 = quad_compute(c, [(mm[1], mm[3]), (mq3, mm[3] ^ mm[4])], lin_mask=mns)
    erase_prod(c, mm[1], mm[2], q3)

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
    # KEEP `q3` ALIVE!

    # =========================================================================
    # STAGE 2: `row_hi4` (on y[1:8], absorbs h_A @3) + `row_B` (KEEP `q3, q33` ALIVE AFTER row_B!)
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
    bank_h4 = c.free[:]
    res_h4 = {3: stash_A[4], 4: stash_A[5], 5: stash_A[6]}
    if not cap60:
        c.x(z[1])  # Flip z[1] to ~s OUTSIDE c.install so both fwd and rev see ~s!
    j_h4 = len(c.ops); blk_h4 = len(c.blocks)
    hA = c.alloc()[0]
    c.swap(hA, c0)
    if cap60:
        src_h4_fwd = [None, None, hA, w4, -2, None, None]
        src_h4_rev = [None, None, None, w4, -2, None, None]
        cin_h4 = -1
    else:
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
    # KEEP `q3` AND `q33` ALIVE RIGHT INTO STAGE 3 (ROW_4_and_tc)!! (saves q3 AND q33 in cap60!)

    # =========================================================================
    # STAGE 3: `ROW_4_and_tc` (consumes live q3 & q33 directly for cap60 + A0 + B0 -> SAVES -5.00 T!)
    # =========================================================================
    mark("ROW_4_and_tc")

    def _finish_A0_B0_from_q3_q33():
        """Given live q3, q33 (3 free wires): compute w_B0 = B_cap[0]^~s and w_A0 = A_cap[0]^~s,
        consuming (freeing) q33 and q3 so ONLY (w_A0, w_B0) remain live (3 free wires left)!"""
        j = len(c.ops)
        if cap60:
            # cap_flag = (~s) & q33 & m4 & m5 & m6 in 3 free wires (ONLY 4.5 T instead of 5.5 T!):
            t4 = compute_prod(c, mns, mq33)            # s1
            t5 = compute_prod(c, wbit(t4), mm[4])      # s2
            mt4 = c.hmr(t4); c.free_([t4])
            pay_prod(c, mns, mq33, mt4)                # 0.00 T! s1 free!
            t6 = compute_prod(c, wbit(t5), mm[5])      # s1
            w_B0 = compute_prod(c, wbit(t6), mm[6])    # s3 -> w_B0 = cap_flag!
            erase_prod(c, wbit(t5), mm[4], t6)         # WAIT: t6 = t5 & m5, erase_prod(t5, m5, t6)!
            raise RuntimeError("See clean inline below")

    # Clean exact block consuming live q3, q33 -> producing (w_A0, w_B0)!
    def _build_A0_B0_consuming_q3_q33():
        j = len(c.ops)
        if cap60:
            # Live: q3, q33 (3 free wires!)
            t4 = compute_prod(c, mns, mq33)            # w1
            t5 = compute_prod(c, wbit(t4), mm[4])      # w2
            mt4 = c.hmr(t4); c.free_([t4])
            pay_prod(c, mns, mq33, mt4)                # 0.00 T! w1 free!
            t6 = compute_prod(c, wbit(t5), mm[5])      # w1
            w_B0 = compute_prod(c, wbit(t6), mm[6])    # w3 -> cap_flag!
            erase_prod(c, wbit(t5), mm[5], t6)         # w1 free!
            mt5 = c.hmr(t5); c.free_([t5])
            pay_prod3(c, mns, mq33, mm[4], mt5)        # 0.50 T! w2 free!
            erase_prod(c, mq3, mm[3], q33)             # frees q33! (3 free wires!)
            w_A0 = compute_prod(c, wbit(w_B0), mm[7])  # (2 free wires!)
        else:
            erase_prod(c, mq3, mm[3], q33)             # frees q33! (4 free wires!)
            w_B0, w_A0 = c.alloc(2)                    # (2 free wires!)
        # Now q3, w_B0, w_A0 live (2 free wires)!
        apply_lin(c, w_A0, mns)
        xor_prod(c, mm[2], mm[5], w_A0)
        xor_prod(c, mm[1], mm[6], w_A0)
        xor_prod(c, mq3, mm[5] ^ mm[6] ^ mm[7], w_A0)
        apply_lin(c, w_B0, mns)
        _u = compute_prod(c, mm[2] ^ mq3, mm[4])
        apply_lin(c, _u, mm[2])
        xor_prod(c, CONST ^ mm[3], wbit(_u), w_B0)
        apply_lin(c, _u, mm[2])
        erase_prod(c, mm[2] ^ mq3, mm[4], _u)
        _p13 = compute_prod(c, mm[1], mm[3])
        xor_prod(c, wbit(_p13), mm[5], w_B0)
        erase_prod(c, mm[1], mm[3], _p13)
        erase_prod(c, mm[1], mm[2], q3)                # frees q3! (3 free wires: ONLY w_A0, w_B0 live!)

        bank_after = c.free[:]  # 3 free wires (w_A0, w_B0 live; q3, q33 FREED!)
        def undo():
            # Reverse: entry has w_A0, w_B0 live (3 free); exit must have q3, q33 live (w_A0, w_B0 FREED)!
            _erase_A0_B0_pair_5free(w_A0, w_B0)  # frees w_A0, w_B0 -> ALL 5 free wires!
            c.reclaim([q3, q33])
            _ac_mask(c, mm[1], mm[2], q3)
            _ac_mask(c, mq3, mm[3], q33)
        c.install(j, undo, bank_after)
        return w_A0, w_B0

    def _erase_A0_B0_pair_5free(w_A0, w_B0):
        mA = c.hmr(w_A0); mB = c.hmr(w_B0)
        c.free_([w_A0, w_B0])  # ALL 5 FREE WIRES!
        pay_lin(c, mns, mA)
        pay_prod(c, mm[2], mm[5], mA)
        pay_prod(c, mm[1], mm[6], mA)
        pay_prod3(c, mm[1], mm[2], mm[5] ^ mm[6] ^ mm[7], mA)
        pay_lin(c, mns, mB)
        pay_prod(c, mm[2], CONST ^ mm[3], mB)
        pay_prod3(c, mm[1], mm[3], mm[5], mB)
        _p14 = compute_prod(c, CONST ^ mm[1], mm[4], cond=mB)
        pay_prod3(c, wbit(_p14), mm[2], CONST ^ mm[3], mB)
        erase_prod(c, CONST ^ mm[1], mm[4], _p14, cond=mB)
        if cap60:
            t1 = compute_prod(c, mns, mm[1], cond=mA)
            t2 = compute_prod(c, wbit(t1), mm[2], cond=mA)
            t3 = compute_prod(c, wbit(t2), mm[3], cond=mA)
            t4 = compute_prod(c, wbit(t3), mm[4], cond=mA)
            t5 = compute_prod(c, wbit(t4), mm[5], cond=mA)
            pay_prod3(c, wbit(t5), mm[6], mm[7], mA)
            c.push_cond(mA); pay_prod(c, wbit(t5), mm[6], mB); c.pop_cond()
            erase_prod(c, wbit(t4), mm[5], t5, cond=mA)
            erase_prod(c, wbit(t3), mm[4], t4, cond=mA)
            erase_prod(c, wbit(t2), mm[3], t3, cond=mA)
            erase_prod(c, wbit(t1), mm[2], t2, cond=mA)
            erase_prod(c, mns, mm[1], t1, cond=mA)
            c.bit_store0(mB, mA)
            t1 = compute_prod(c, mns, mm[1], cond=mB)
            t2 = compute_prod(c, wbit(t1), mm[2], cond=mB)
            t3 = compute_prod(c, wbit(t2), mm[3], cond=mB)
            t4 = compute_prod(c, wbit(t3), mm[4], cond=mB)
            pay_prod3(c, wbit(t4), mm[5], mm[6], mB)
            erase_prod(c, wbit(t3), mm[4], t4, cond=mB)
            erase_prod(c, wbit(t2), mm[3], t3, cond=mB)
            erase_prod(c, wbit(t1), mm[2], t2, cond=mB)
            erase_prod(c, mns, mm[1], t1, cond=mB)

    def _recompute_A0_B0_from_5free(w_A0_tgt, w_B0_tgt):
        """Called in undo of erase_A0_B0 (starts from 5 free wires including w_A0_tgt, w_B0_tgt)."""
        c.reclaim([w_B0_tgt])
        c.free.remove(w_A0_tgt); c.free.insert(0, w_A0_tgt)
        _q3 = compute_prod(c, mm[1], mm[2])
        _mq3 = wbit(_q3)
        if cap60:
            t2 = compute_prod(c, mns, _mq3)
            t3 = compute_prod(c, wbit(t2), mm[3])
            mt2 = c.hmr(t2); c.free_([t2])
            pay_prod(c, mns, _mq3, mt2)
            t4 = compute_prod(c, wbit(t3), mm[4])
            t5 = compute_prod(c, wbit(t4), mm[5])
            compute_prod(c, wbit(t5), mm[6], out=w_B0_tgt)
            erase_prod(c, wbit(t4), mm[5], t5)
            erase_prod(c, wbit(t3), mm[4], t4)
            mt3 = c.hmr(t3); c.free_([t3])
            pay_prod3(c, mns, _mq3, mm[3], mt3)
            c.reclaim([w_A0_tgt])
            compute_prod(c, wbit(w_B0_tgt), mm[7], out=w_A0_tgt)
        else:
            c.reclaim([w_A0_tgt])
        apply_lin(c, w_A0_tgt, mns)
        xor_prod(c, mm[2], mm[5], w_A0_tgt)
        xor_prod(c, mm[1], mm[6], w_A0_tgt)
        xor_prod(c, _mq3, mm[5] ^ mm[6] ^ mm[7], w_A0_tgt)
        apply_lin(c, w_B0_tgt, mns)
        _u = compute_prod(c, mm[2] ^ _mq3, mm[4])
        apply_lin(c, _u, mm[2])
        xor_prod(c, CONST ^ mm[3], wbit(_u), w_B0_tgt)
        apply_lin(c, _u, mm[2])
        erase_prod(c, mm[2] ^ _mq3, mm[4], _u)
        _p13 = compute_prod(c, mm[1], mm[3])
        xor_prod(c, wbit(_p13), mm[5], w_B0_tgt)
        erase_prod(c, mm[1], mm[3], _p13)
        erase_prod(c, mm[1], mm[2], _q3)

    w_A0, w_B0 = _build_A0_B0_consuming_q3_q33()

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
        c.push_cond(mtc); pay_maj(c, wbit(_a) ^ wbit(_b) ^ s_sq1, wbit(w_A0), wbit(w_B0), mtc); c.pop_cond()
        erase_maj(c, h012, h_list[3], h_list[4], _b, cond=mtc)
        erase_maj(c, h_list[0], h_list[1], h_list[2], _a, cond=mtc)

    j_ctc = len(c.ops)
    w_tc = _compute_tc_from_AB()
    bank_ctc = c.free[:]
    def undo_ctc():
        _erase_tc_from_AB(w_tc)
        c.reclaim([w_tc])
    c.install(j_ctc, undo_ctc, bank_ctc)

    src4, t4 = row_src(4, len(y))
    add_c0(src4, y, w_tc, False)  # NOT last c0 — row(5+6) is next!
    untouch(4, t4)

    j_etc = len(c.ops)
    bank_etc = c.free[:]
    _erase_tc_from_AB(w_tc)
    def undo_etc():
        _compute_tc_from_AB(w_tc_tgt=w_tc)
    c.install(j_etc, undo_etc, bank_etc)

    j_eab = len(c.ops)
    _erase_A0_B0_pair_5free(w_A0, w_B0)
    def undo_eab():
        _recompute_A0_B0_from_5free(w_A0, w_B0)
    c.install(j_eab, undo_eab)

    # =========================================================================
    # STAGE 4: `row(5+6)` (early 8-bit, is_last_c0=True!) with cin = c_sq1 = first | second
    # =========================================================================
    mark("ROW_56_and_csq1")
    w_csq1 = compute_prod(c, CONST ^ first, CONST ^ second)
    c.x(w_csq1)
    for q in (z[9], z[8], z[7], z[6]): c.cx(z[5], q)
    c.cx(z[7], z[6])
    k2 = c.and_compute(z[8], z[6])
    k3 = c.and_compute(z[7], k2)
    c.cx(z[6], z[8]); c.cx(z[7], z[6]); c.cx(k2, z[7]); c.cx(k3, z[6])
    add_c0([z[9], z[8], z[7], z[6]], y, w_csq1, True)
    c.cx(k3, z[6]); c.cx(k2, z[7]); c.cx(z[7], z[6]); c.cx(z[6], z[8])
    c.and_erase(z[7], k2, k3); c.and_erase(z[8], z[6], k2)
    c.cx(z[7], z[6])
    for q in (z[6], z[7], z[8], z[9]): c.cx(z[5], q)
    c.x(w_csq1)
    erase_prod(c, CONST ^ first, CONST ^ second, w_csq1)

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
    # STAGE 7: Tail `64*~s + 128*s` + 0-T Clifford fixup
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


def build_oct8_v3(c=None, L_w=None, T_w=None, carry_bits=3):
    """V3 optimized wire-agnostic Q35 FIVE for j61_L7_h5_oct8_13and_Hge0_cap60 (ZERO CAP!!).
    Key V3 improvements:
      - `row_R` STASHED @5 (5.00 T fwd -> -2.00 T!), absorbed @5 by `row_b8_hi` (y[1:8]) using b3 = m1&(m2^m3) (0 T erase, NO q3 needed!)
      - Keeps `q3` alive from `row_b8_lo` -> `ROW_4_and_tc` (saves -2.00 T on w_R0!)
      - Eliminates wasted q3 recompute in `row_b8_lo`!"""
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
    #   src = [R1^~s, R2^~s, R3^~s, ~s@3, ~s@4], cin = r6_0 (z[8]), stashed @5 into c0!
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
    jR = len(c.ops); blkR = len(c.blocks)
    srcR_full = [w_R1, w_R2, w_R3, -1, -2, None, None, None]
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
    c.ops[jR + 1 : -1] = splice(c, c.ops[jR + 1 : -1], {-1, -2}, z[1], lambda q_id, t: c.x(t))
    c.blocks[blkR] = splice(c, c.blocks[blkR], {-1, -2}, z[1], lambda q_id, t: c.x(t))
    fR = c.ops[jR:]
    c.rows.append(["FIVE", list(y[:5] + [c0]), srcR_full, z[8], len(c.free), len(c.free) + 1,
                   c.toffolis_exp(fR), c.toffolis_exp(c.rev(fR))])
    c.cx(z[6], z[8])

    q3 = compute_prod(c, mm[1], mm[2])
    mq3 = wbit(q3)
    erase_R1(w_R1)
    quad_erase(c, w_R2, [(mm[1], mm[4]), (mq3, mm[4] ^ mm[5])], lin_mask=mns)
    quad_erase(c, w_R3, [(mq3, mm[4])], lin_mask=mns)
    # KEEP `q3` ALIVE!

    # =========================================================================
    # STAGE 2: `row_b8_hi` (on y[1:8], absorbs h_R @5!) + `row_b8_lo`!
    #   b3 = m1 & (m2 ^ m3) (1 AND, 0 T erase without q3!!), b4 = q33 = q3 & m3 (1 AND, 0.50 T pay_prod3 without q3!)
    #   Compute b3, q33 using live q3 -> erase q3 (0 T!) -> run `row_b8_hi` absorbing h_R @5 (b3, q33, h_R = 3 wires -> 2 FREE!) ->
    #   Erase b3 (0 T!) -> recompute q3 (for BOTH erasing q33 for 0 T AND computing b0, b2 AND w_R0!!) -> KEEP q3!
    # =========================================================================
    mark("ROW_b8_pure")
    w_b3 = compute_prod(c, mm[1], mm[2] ^ mm[3])
    w_q33 = compute_prod(c, mq3, mm[3])
    erase_prod(c, mm[1], mm[2], q3)  # frees q3 -> live: w_b3, w_q33 = 2 wires -> 3 FREE!

    apply_lin(c, w_b3, mns)
    apply_lin(c, w_q33, mns)
    c.x(z[1])  # z[1] = ~s (2*~s as cin of y[1:8]!)
    bank_bhi = c.free[:]
    j_bhi = len(c.ops)
    hR = c.alloc()[0]
    c.swap(hR, c0)
    # y[1:8]: idx 0=col1, 1=col2, 2=col3 (w_b3), 3=col4 (w_q33), 4=col5 (hR!), 5=col6, 6=c0
    # reserved carry into idx 5 (col 6) = stash_R[6]!
    src_bhi_fwd = [None, None, w_b3, w_q33, hR, None, None]
    src_bhi_rev = [None, None, w_b3, w_q33, None, None, None]
    debts_bhi = NW.fwd(c, src_bhi_fwd, y[1:8], z[1], reserved={5: stash_R[6]})
    c.ops.append(("HMR", hR, stash_R[5]))
    c.free_([hR])
    def undo_bhi():
        c.free_([c0])
        c.flip(y[1:-1])
        game_c0(src_bhi_rev[:-1], y[1:8], z[1], debts_bhi, len(c.free))
        c.flip(y[1:-1])
        c.reclaim([c0])
    c.install(j_bhi, undo_bhi, bank_bhi)
    c.x(z[1])
    f_bhi = c.ops[j_bhi:]
    c.rows.append(["FIVE", list(y[1:8]), src_bhi_fwd, z[1], len(bank_bhi) - 1, len(bank_bhi) + 1,
                   c.toffolis_exp(f_bhi), c.toffolis_exp(c.rev(f_bhi))])

    apply_lin(c, w_q33, mns)
    apply_lin(c, w_b3, mns)
    erase_prod(c, mm[1], mm[2] ^ mm[3], w_b3)  # 0.00 T!

    # Recompute q3 to erase w_q33 (0 T!), then compute b0, b2 AND KEEP q3?
    # Wait: during row_b8_lo, w_b0, w_p23, w_b2 = 3 wires (so q3 must be erased during row_b8_lo!).
    # Instead: erase w_q33 via pay_prod3(m1, m2, m3) (ONLY 0.50 T!), then compute q3 ONCE for row_b8_lo ->
    # Wait: compare:
    #   Option A: recompute q3 (1 T), erase w_q33 (0 T), compute b0, b2, erase q3 (0 T) -> 1.00 T!
    #   Option B: erase w_q33 via pay_prod3 (0.50 T), compute q3 (1 T), compute b0, b2, erase q3 (0 T) -> 1.50 T!
    # Option A is CHEAPER by -0.50 T each way (-1.00 T)!
    q3 = compute_prod(c, mm[1], mm[2])
    mq3 = wbit(q3)
    erase_prod(c, mq3, mm[3], w_q33)  # 0.00 T!

    # Now `row_b8_lo` (`q3` live!):
    w_p23 = compute_prod(c, mm[2], mm[3])
    def compute_b0_b2_consume_q3():
        j = len(c.ops)
        w0 = compute_prod(c, mq3, CONST ^ mm[3])
        apply_lin(c, w0, mns)
        w2 = compute_prod(c, mm[1] ^ mq3, mm[3])
        apply_lin(c, w2, mm[1] ^ mns)
        erase_prod(c, mm[1], mm[2], q3)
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

    def erase_b0_b2_leave_q3(w0, w2):
        """Erase w0, w2 AND recompute q3 -> actually just erase w0, w2 via pay_prod3 (1.00 T),
        NO q3 recompute in forward! (In undo, recomputes q3 to rebuild w0, w2!)"""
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
    erase_b0_b2_leave_q3(w_b0, w_b2)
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
        c.push_cond(mtc); pay_maj(c, wbit(_a) ^ wbit(_b) ^ s_sq1, wbit(w_R0), wbit(w_B0c), mtc); c.pop_cond()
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
    # STAGE 7: Tail `64*~s + 128*s` + 0-T Clifford fixup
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


def run_check(label, build_fn, H_ref, carry_bits):
    c, y, marks = build_fn()
    rev = c.rev(c.ops)
    fwd_t = c.toffolis_exp(c.ops)
    rev_t = c.toffolis_exp(rev)
    tot_t = fwd_t + rev_t
    row_tot = sum(r[6] + r[7] for r in c.rows)
    p = np.r_[np.arange(-(1 << 19), -(1 << 19) + 16384),
              np.arange(-16384, 16384),
              np.arange((1 << 19) - 16384, 1 << 19)].astype(np.int64)
    s = core.K.Sim(len(p), 35, seed=9100 + carry_bits)
    s.set_word(range(20), p)
    s.set_word(range(20, 29), (p * 617 + 37) & 511)
    init = s.q.copy()
    s.run(c.ops)
    obs = s.get_word(y)
    mask_out = (1 << (7 + carry_bits)) - 1
    exp = ((p & 127) + H_ref[(p >> 7) + 4096]) & mask_out
    assert np.array_equal(obs, exp), f"{label} FWD MISMATCH!"
    assert np.array_equal(init[7:29], s.q[7:29]) and not s.q[c.free].any()
    s.run(rev)
    assert np.array_equal(s.q, init) and not s.sign.any(), f"{label} REV FAIL! sign={s.sign.sum()}"
    c.ops.extend(rev)
    tmp = HERE / f"_tmp_champ_{label}.kmx"
    tmp.write_bytes(core.K.kmx_text(c, list(range(29))).encode())
    aud = audit_kmx(tmp)
    assert abs(aud["expected"] - tot_t) < 1e-9
    ops_p, _, _ = B_mod.parse_kmx(tmp)
    keys = sorted({o.bit for o in ops_p if o.code == B_mod.C_BINV})
    rows = np.r_[np.arange(0, 1024), np.arange((1 << 19) - 1024, 1 << 19)].astype(np.int64)
    for a in range(1 << len(keys)):
        forced = {b: (a >> i) & 1 for i, b in enumerate(keys)}
        rep = proof_batch(tmp, rows, forced)
        assert rep["residual_signs"] == 0 and rep["input_restored"] and rep["scratch_clean"]
    tmp.unlink()
    print(f"[PASS] {label:34s} | peak={c.peak} free={len(c.free)} | fwd={fwd_t:6.2f} rev={rev_t:6.2f} TOT={tot_t:7.3f} T | rows={row_tot:6.2f} nonrow={tot_t-row_tot:6.2f} | static={aud['static']} meas={aud['measurements']} | proof={1<<len(keys)}x OK!", flush=True)


if __name__ == "__main__":
    H_4q_cap = np.load(CURVE / "H_j61_L7_h5_4q2and_Hge0_cap60.npy")
    H_4q_noc = np.load(CURVE / "H_j61_L7_h5_4q2and_nocap_ubm1.npy")
    H_oct8 = make_h_oct8_l7()
    run_check("4q2and_Hge0_cap60_7_3", lambda: build_4q2and_v3(carry_bits=3, cap60=True), H_4q_cap, 3)
    run_check("4q2and_Hge0_cap60_7_2", lambda: build_4q2and_v3(carry_bits=2, cap60=True), H_4q_cap, 2)
    run_check("4q2and_nocap_ubm1_7_3", lambda: build_4q2and_v3(carry_bits=3, cap60=False), H_4q_noc, 3)
    run_check("4q2and_nocap_ubm1_7_2", lambda: build_4q2and_v3(carry_bits=2, cap60=False), H_4q_noc, 2)
    run_check("oct8_13and_Hge0_cap60_7_3", lambda: build_oct8_v3(carry_bits=3), H_oct8, 3)
    run_check("oct8_13and_Hge0_cap60_7_2", lambda: build_oct8_v3(carry_bits=2), H_oct8, 2)
