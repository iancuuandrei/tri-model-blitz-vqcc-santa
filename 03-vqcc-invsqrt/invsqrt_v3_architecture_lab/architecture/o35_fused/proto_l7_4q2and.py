# SPDX-License-Identifier: Apache-2.0
"""Complete gate-level Q35 FIVE prototype & EXACT audit for:
  - j61_L7_h5_4q2and_Hge0_cap60 (EXACT match to architecture/o35_curve/H_j61_L7_h5_4q2and_Hge0_cap60.npy!)
  - j61_L7_h5_4q2and_nocap_ubm1 (EXACT match to architecture/o35_curve/H_j61_L7_h5_4q2and_nocap_ubm1.npy!)
Supports BOTH 7+3 (carry_bits=3, 10 output bits, 3 clean wires) AND 7+2 (carry_bits=2, 9 output bits, 4 clean wires)!"""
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
from proto_five_square import _add_row_early, _add_row_full
from proto_five_4q import _ac_mask, quad_compute, quad_erase
from _test_l7_engine import Astra3


def build_l7_4q2and(c=None, L_w=None, T_w=None, carry_bits=3, cap60=True):
    """Build exact wire-agnostic Q35 FIVE for j61_L7_h5_4q2and_{Hge0_cap60 | nocap_ubm1}."""
    assert carry_bits in (2, 3)
    if c is None:
        c = core.Tape(35)
        c.reclaim(range(22, 29))  # 0..28 live, 29..34 clean (6 free!)
    if L_w is None: L_w = list(range(7))
    if T_w is None: T_w = list(range(7, 20))
    assert len(L_w) == 7 and len(T_w) == 13 and len(c.free) >= 6
    c.tag("FIVE")

    z = [None] + list(T_w)[::-1]  # z[1]=s=T[12], ..., z[13]=T[0]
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

    B_list = [at_m(i, 15 - i) for i in range(2, 8)]  # 6 bits: (2,13)..(7,8)
    h_list = [at_m(i, 16 - i) for i in range(3, 8)]  # 5 bits: (3,13)..(7,9)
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
    else:
        mhi, mlo_a, mlo_b = c.bit(), c.bit(), c.bit()
        add_c0 = lambda src, tgt, cin, last: _add_row_early(c, src, tgt, cin, mhi, mlo_a, mlo_b, is_last_c0_only=last)
        add_c1 = lambda src, tgt, cin, last: _add_row_full(c, src, tgt, cin, mhi, mlo_a, is_last_c1=False)
        add_c2 = lambda src, tgt, cin, last: _add_row_full(c, src, tgt, cin, mhi, mlo_a, is_last_c1=last)

    c.flip(L_w)
    c0 = c.alloc()[0]
    y = L_w + [c0]  # 8 bits, 5 free wires!

    # =========================================================================
    # STAGE 1: `row_A` (early 8-bit)
    #   src = [A1^~s, A2^~s, A3^~s], cin = r6_0 (in-place z[8]!)
    # =========================================================================
    mark("ROW_A_cubic")
    q3 = compute_prod(c, mm[1], mm[2])
    mq3 = wbit(q3)
    w_A1 = quad_compute(c, [(mm[1], mm[5]), (mq3, mm[5] ^ mm[6])], lin_mask=mns)
    w_A2 = quad_compute(c, [(mm[2], mm[3]), (mm[1], mm[4]), (mq3, mm[3] ^ mm[4] ^ mm[5])], lin_mask=mns)
    w_A3 = quad_compute(c, [(mm[1], mm[3]), (mq3, mm[3] ^ mm[4])], lin_mask=mns)
    erase_prod(c, mm[1], mm[2], q3)

    c.cx(z[6], z[8])  # z[8] = r6_0
    add_c0([w_A1, w_A2, w_A3], y, z[8], False)
    c.cx(z[6], z[8])

    q3 = compute_prod(c, mm[1], mm[2])
    mq3 = wbit(q3)
    quad_erase(c, w_A3, [(mm[1], mm[3]), (mq3, mm[3] ^ mm[4])], lin_mask=mns)
    quad_erase(c, w_A2, [(mm[2], mm[3]), (mm[1], mm[4]), (mq3, mm[3] ^ mm[4] ^ mm[5])], lin_mask=mns)
    quad_erase(c, w_A1, [(mm[1], mm[5]), (mq3, mm[5] ^ mm[6])], lin_mask=mns)
    # KEEP `q3` ALIVE!

    # =========================================================================
    # STAGE 2: `row_B` + `row_hi4` (early 8-bit, ZERO q3/q33 recompute!)
    # =========================================================================
    mark("ROW_B_and_hi4")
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
    if not cap60:
        c.x(z[1])  # cap60=False (ub=-1): const_add = 98 = 96 + 2 -> cin = ~s; cap60=True (ub=+1): cin = s!
    add_c0([w_B1, q33, z[2], q3], y, z[1], False)
    if not cap60:
        c.x(z[1])
    c.x(z[2])
    apply_lin(c, q33, mns)
    c.cx(q33, q3)
    erase_B1(w_B1)

    w4 = quad_compute(c, [(mns, mq3), (ms, mq33)], lin_mask=mns)
    if cap60:
        j_h4 = len(c.ops); blk_h4 = len(c.blocks)
        add_c0([None, None, None, w4, -2, None, None], y[1:8], -1, False)
        c.ops[j_h4 + 1 : -1] = splice(c, c.ops[j_h4 + 1 : -1], {-1, -2}, z[1], lambda q_id, t: c.x(t))
        c.blocks[blk_h4] = splice(c, c.blocks[blk_h4], {-1, -2}, z[1], lambda q_id, t: c.x(t))
    else:
        c.x(z[1])
        add_c0([None, None, None, w4, z[1], None, None], y[1:8], ONE, False)
        c.x(z[1])

    quad_erase(c, w4, [(mns, mq3), (ms, mq33)], lin_mask=mns)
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
    # STAGE 4: `row(4)` (early 8-bit, 5 FREE WIRES!! is_last_c0=True!) with cin = w_tc!
    #   Compute w_a = a^b (1 wire -> 4 free!), compute w_tc (uses 4 free -> leaves 3 free!),
    #   run row(4) (w_a, w_tc live = 2 wires -> C_fwd=3!!), erase w_tc (4 free wires!),
    #   then build w_csq2 = maj(a, b, s_sq1) using already-live w_a, erase a, b -> ONLY w_csq2 live!
    # =========================================================================
    mark("ROW_4_and_tc")

    def _xor_prod_c(mA, mB, tgt, cond=None):
        if cond is None:
            xor_prod(c, mA, mB, tgt)
        else:
            c.push_cond(cond)
            xor_prod(c, mA, mB, tgt)
            c.pop_cond()

    def _compute_A0_B0_3wire(cond=None):
        w_B0 = compute_prod(c, mm[2], CONST ^ mm[3], cond=cond)
        apply_lin(c, w_B0, mns, cond=cond)
        _q1 = compute_prod(c, CONST ^ mm[1], mm[2], cond=cond)
        _p34 = compute_prod(c, CONST ^ mm[3], mm[4], cond=cond)
        _xor_prod_c(wbit(_q1), wbit(_p34), w_B0, cond=cond)
        erase_prod(c, CONST ^ mm[3], mm[4], _p34, cond=cond)
        erase_prod(c, CONST ^ mm[1], mm[2], _q1, cond=cond)
        _p13 = compute_prod(c, mm[1], mm[3], cond=cond)
        _xor_prod_c(wbit(_p13), mm[5], w_B0, cond=cond)
        erase_prod(c, mm[1], mm[3], _p13, cond=cond)

        w_A0 = compute_prod(c, mm[2], mm[5], cond=cond)
        apply_lin(c, w_A0, mns, cond=cond)
        _xor_prod_c(mm[1], mm[6], w_A0, cond=cond)
        _q3 = compute_prod(c, mm[1], mm[2], cond=cond)
        _xor_prod_c(wbit(_q3), mm[5] ^ mm[6] ^ mm[7], w_A0, cond=cond)
        erase_prod(c, mm[1], mm[2], _q3, cond=cond)
        return w_A0, w_B0

    def _pay_A0_B0_hmr(w_A0, w_B0, cond=None):
        mA = c.hmr(w_A0); c.free_([w_A0])
        if cond is not None: c.push_cond(cond)
        pay_lin(c, mns, mA)
        pay_prod(c, mm[2], mm[5], mA)
        pay_prod(c, mm[1], mm[6], mA)
        pay_prod3(c, mm[1], mm[2], mm[5] ^ mm[6] ^ mm[7], mA)
        if cond is not None: c.pop_cond()

        mB = c.hmr(w_B0); c.free_([w_B0])
        if cond is not None: c.push_cond(cond)
        pay_lin(c, mns, mB)
        pay_prod(c, mm[2], CONST ^ mm[3], mB)
        pay_prod3(c, mm[1], mm[3], mm[5], mB)
        if cond is None:
            _p14 = compute_prod(c, CONST ^ mm[1], mm[4], cond=mB)
            pay_prod3(c, wbit(_p14), mm[2], CONST ^ mm[3], mB)
            erase_prod(c, CONST ^ mm[1], mm[4], _p14, cond=mB)
        else:
            c.pop_cond()
            _p14 = compute_prod(c, CONST ^ mm[1], mm[4], cond=cond)
            c.push_cond(cond)
            pay_prod3(c, wbit(_p14), mm[2], CONST ^ mm[3], mB)
            c.pop_cond()
            erase_prod(c, CONST ^ mm[1], mm[4], _p14, cond=cond)

    def _cap7_action(action_fn, cond=None):
        t1 = compute_prod(c, mns, mm[1], cond=cond)
        t2 = compute_prod(c, wbit(t1), mm[2], cond=cond)
        mt1 = c.hmr(t1); c.free_([t1])
        if cond is not None: c.push_cond(cond)
        pay_prod(c, mns, mm[1], mt1)
        if cond is not None: c.pop_cond()
        t3 = compute_prod(c, wbit(t2), mm[3], cond=cond)
        mt2 = c.hmr(t2); c.free_([t2])
        if cond is not None: c.push_cond(cond)
        pay_prod3(c, mns, mm[1], mm[2], mt2)
        if cond is not None: c.pop_cond()
        t4 = compute_prod(c, wbit(t3), mm[4], cond=cond)
        t5 = compute_prod(c, wbit(t4), mm[5], cond=cond)
        mt4 = c.hmr(t4); c.free_([t4])
        if cond is not None: c.push_cond(cond)
        pay_prod(c, wbit(t3), mm[4], mt4)
        if cond is not None: c.pop_cond()
        t6 = compute_prod(c, wbit(t5), mm[6], cond=cond)
        mt5 = c.hmr(t5); c.free_([t5])
        if cond is not None: c.push_cond(cond)
        pay_prod3(c, wbit(t3), mm[4], mm[5], mt5)
        if cond is not None: c.pop_cond()

        action_fn(t6)

        mt6 = c.hmr(t6); c.free_([t6])
        if cond is None:
            rt4 = compute_prod(c, wbit(t3), mm[4], cond=mt6)
            pay_prod3(c, wbit(rt4), mm[5], mm[6], mt6)
            erase_prod(c, wbit(t3), mm[4], rt4, cond=mt6)
        else:
            rt4 = compute_prod(c, wbit(t3), mm[4], cond=cond)
            c.push_cond(cond); pay_prod3(c, wbit(rt4), mm[5], mm[6], mt6); c.pop_cond()
            erase_prod(c, wbit(t3), mm[4], rt4, cond=cond)
        mt3 = c.hmr(t3); c.free_([t3])
        if cond is None:
            rt1 = compute_prod(c, mns, mm[1], cond=mt3)
            pay_prod3(c, wbit(rt1), mm[2], mm[3], mt3)
            erase_prod(c, mns, mm[1], rt1, cond=mt3)
        else:
            rt1 = compute_prod(c, mns, mm[1], cond=cond)
            c.push_cond(cond); pay_prod3(c, wbit(rt1), mm[2], mm[3], mt3); c.pop_cond()
            erase_prod(c, mns, mm[1], rt1, cond=cond)

    # Compute w_a = a ^ b (1 wire -> 4 free wires!)
    w_a = compute_maj(c, h_list[0], h_list[1], h_list[2])
    w_b = compute_maj(c, h012, h_list[3], h_list[4])
    c.cx(w_b, w_a)
    erase_maj(c, h012, h_list[3], h_list[4], w_b)

    def _compute_tc(w_tc_tgt=None):
        """Runs with w_a live (4 free wires -> if w_tc_tgt provided, 3 free wires + w_tc_tgt)."""
        w_A0, w_B0 = _compute_A0_B0_3wire(cond=None)
        if w_tc_tgt is None:
            w_tc = compute_maj(c, wbit(w_a) ^ s_sq1, wbit(w_A0), wbit(w_B0))
        else:
            w_tc = w_tc_tgt
            compute_maj(c, wbit(w_a) ^ s_sq1, wbit(w_A0), wbit(w_B0), out=w_tc)
        _pay_A0_B0_hmr(w_A0, w_B0, cond=None)
        if cap60:
            def act(t6):
                u7 = compute_prod(c, wbit(w_a) ^ s_sq1, CONST ^ mm[7])
                xor_prod(c, wbit(t6), CONST ^ wbit(u7), w_tc)
                erase_prod(c, wbit(w_a) ^ s_sq1, CONST ^ mm[7], u7)
            _cap7_action(act, cond=None)
        return w_tc

    def _erase_tc(w_tc):
        """Runs with w_a live (4 free wires after freeing w_tc!)."""
        mtc = c.hmr(w_tc); c.free_([w_tc])
        w_A0, w_B0 = _compute_A0_B0_3wire(cond=mtc)
        c.push_cond(mtc)
        pay_maj(c, wbit(w_a) ^ s_sq1, wbit(w_A0), wbit(w_B0), mtc)
        c.pop_cond()
        _pay_A0_B0_hmr(w_A0, w_B0, cond=mtc)
        if cap60:
            def act(t6):
                c.push_cond(mtc)
                c.z(t6, mtc)
                pay_prod3(c, wbit(t6), wbit(w_a) ^ s_sq1, CONST ^ mm[7], mtc)
                c.pop_cond()
            _cap7_action(act, cond=mtc)

    j_ctc = len(c.ops)
    w_tc = _compute_tc()
    bank_ctc = c.free[:]
    def undo_ctc():
        _erase_tc(w_tc)
        c.reclaim([w_tc])
    c.install(j_ctc, undo_ctc, bank_ctc)

    # Run `row(4)` (early 8-bit, is_last_c0=True!, `w_a` and `w_tc` live -> C_fwd = 3!)
    src4, t4 = row_src(4, len(y))
    add_c0(src4, y, w_tc, True)
    untouch(4, t4)

    # Erase w_tc BEFORE allocating c1 (so bank has 4 free wires including w_tc for BOTH fwd and rev!)
    j_etc = len(c.ops)
    bank_etc = c.free[:]
    _erase_tc(w_tc)
    def undo_etc():
        # bank_etc does NOT have w_tc (it has 3 free wires, and w_tc is the target wire = |0>!).
        # Inside _compute_tc(w_tc_tgt=w_tc), we need 3 scratch wires BEFORE writing w_tc -> bank_etc HAS 3 free wires!
        # Wait: _compute_A0_B0_3wire uses 3 wires (fits in bank_etc = 3!), then compute_maj writes w_tc (0 free!),
        # then _pay_A0_B0_hmr frees 2 -> 3 free wires -> _cap7_action uses 3 free wires -> FITS EXACTLY!!
        _compute_tc(w_tc_tgt=w_tc)
    c.install(j_etc, undo_etc, bank_etc)

    # =========================================================================
    # STAGE 5: `row(3)` (9-bit! BEFORE c2!) with cin = w_csq2 = maj(a, b, s_sq1)
    #   Reuse already-live w_a (holding a^b) to build w_csq2 BEFORE allocating c1!
    # =========================================================================
    mark("ROW_3_and_csq2")
    # Recompute w_b, restore w_a = a, compute w_csq2, erase w_b and w_a (0 T!) -> ONLY w_csq2 live!
    def compute_csq2_from_wa():
        j = len(c.ops)
        _wb = compute_maj(c, h012, h_list[3], h_list[4])
        c.cx(_wb, w_a)  # w_a holds a!
        w_c = compute_maj(c, wbit(w_a), wbit(_wb), s_sq1)
        erase_maj(c, h012, h_list[3], h_list[4], _wb)
        erase_maj(c, h_list[0], h_list[1], h_list[2], w_a)
        bank = c.free[:]  # w_c live, w_a FREED -> 4 free wires!
        def undo():
            # Reverse: w_c live, w_a NOT live -> must restore w_a = a^b and free w_c!
            mc = c.hmr(w_c); c.free_([w_c])
            # Compute a (into w_a!) and b (into tmp), pay maj(a, b, s_sq1, mc), then cx(b, w_a), erase b!
            compute_maj(c, h_list[0], h_list[1], h_list[2], out=w_a)
            _rb = compute_maj(c, h012, h_list[3], h_list[4])
            c.push_cond(mc); pay_maj(c, wbit(w_a), wbit(_rb), s_sq1, mc); c.pop_cond()
            c.cx(_rb, w_a)
            erase_maj(c, h012, h_list[3], h_list[4], _rb)
            c.reclaim([w_c])
        c.install(j, undo, bank)
        return w_c

    w_csq2 = compute_csq2_from_wa()
    # Now ONLY w_csq2 live (1 wire -> 4 free)! Allocate c1 -> 3 free!
    c1 = c.alloc()[0]
    y.append(c1)

    src3, t3 = row_src(3, len(y))
    add_c1(src3, y, w_csq2, True)
    untouch(3, t3)

    # Erase w_csq2 cleanly (4 free wires after freeing w_csq2; 3 free wires in undo_ecsq2!)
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
    # STAGE 6: `row(2)` & `row(1)` (10-bit for 7+3 / 9-bit for 7+2) with B0, B1!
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
    # STAGE 7: Add `64*~s + 128*s` on [L6, c0, c1 (, c2)] + 0-T Clifford fixup!
    #   Carry into c0 is (s | L6) = ~(~s & ~L6)! Then L6 ^= ~s!
    #   3 ANDs fwd + 3 rev = 6.00 T for 7+3; 2 ANDs fwd + 2 rev = 4.00 T for 7+2!
    # =========================================================================
    mark("TAIL_64_128")
    u_c7 = compute_prod(c, mns, CONST ^ wbit(L_w[6]))
    c.x(u_c7)  # u_c7 = s | L6!
    clean_inc(c, y[7:], u_c7)
    c.x(u_c7)
    erase_prod(c, mns, CONST ^ wbit(L_w[6]), u_c7)
    apply_lin(c, L_w[6], mns)  # L6 ^= ~s!

    # Final 0-T Clifford fixup: flip all y, then add +2 to carry!
    # Check both ub=+1 (M=4127, const_add=97 -> 4254+97 = 4351 = 4*1024 + 255 -> ~y = X + 768 -> add +2 to carry!)
    # and ub=-1 (M=4126, const_add=98 -> 4253+98 = 4351 -> EXACT SAME +2 to carry!!)
    c.flip(y)
    if carry_bits == 3:
        c.cx(y[8], y[9])  # c2 ^= c1
        c.x(y[8])         # c1 ^= 1
    else:
        c.x(y[8])         # c1 ^= 1 (mod 4: +2!)

    return c, y, stage_marks


def test_variant(carry_bits, cap60):
    nm = f"j61_L7_h5_4q2and_{'Hge0_cap60' if cap60 else 'nocap_ubm1'}"
    H_ref = np.load(CURVE / f"H_{nm}.npy")
    c, y, marks = build_l7_4q2and(carry_bits=carry_bits, cap60=cap60)
    rev = c.rev(c.ops)
    fwd_t = c.toffolis_exp(c.ops)
    rev_t = c.toffolis_exp(rev)
    tot_t = fwd_t + rev_t
    print(f"\n=== {nm} (7+{carry_bits}) | peak={c.peak} free={len(c.free)} | fwd={fwd_t:.3f} rev={rev_t:.3f} TOT={tot_t:.3f} T ===", flush=True)
    marks_end = marks + [("END", len(c.ops))]
    for (sn, i0), (_, i1) in zip(marks, marks_end[1:]):
        sub = c.ops[i0:i1]
        sf = c.toffolis_exp(sub); sr = c.toffolis_exp(c.rev(sub))
        print(f"  stage {sn:18s}: fwd={sf:6.2f} rev={sr:6.2f} tot={sf+sr:6.2f} T", flush=True)
    row_tot = sum(r[6] + r[7] for r in c.rows)
    print(f"  Rows subtotal ({len(c.rows)} rows) = {row_tot:.2f} T | Non-row (bitgen+tail) = {tot_t - row_tot:.2f} T", flush=True)

    # Test K.Sim on 65,536 stratified P (incl. boundaries and cap60 region T=4095!)
    p = np.r_[np.arange(-(1 << 19), -(1 << 19) + 16384),
              np.arange(-16384, 16384),
              np.arange((1 << 19) - 16384, 1 << 19)].astype(np.int64)
    s = core.K.Sim(len(p), 35, seed=3141 + 10 * carry_bits + int(cap60))
    s.set_word(range(20), p)
    s.set_word(range(20, 29), (p * 617 + 37) & 511)
    init = s.q.copy()
    s.run(c.ops)
    obs = s.get_word(y)
    mask_out = (1 << (7 + carry_bits)) - 1
    exp = ((p & 127) + H_ref[(p >> 7) + 4096]) & mask_out
    if not np.array_equal(obs, exp):
        ix = np.flatnonzero(obs != exp)[:10]
        for ii in ix:
            print(f"  MISMATCH P={p[ii]} T={p[ii]>>7} L={p[ii]&127}: obs={obs[ii]} exp={exp[ii]} diff={(obs[ii]-exp[ii])&mask_out}", flush=True)
        raise AssertionError("FWD MISMATCH!")
    assert np.array_equal(init[7:29], s.q[7:29]) and not s.q[c.free].any()
    print(f"  FWD EXACT MATCH ON {len(p)} P!!", flush=True)
    s.run(rev)
    assert np.array_equal(s.q, init) and not s.sign.any(), f"REV FAIL! sign={s.sign.sum()}"
    print("  REV EXACT MATCH (0 residual signs)!!", flush=True)

    c.ops.extend(rev)
    tmp = HERE / f"_tmp_l7_4q_{carry_bits}_{int(cap60)}.kmx"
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
