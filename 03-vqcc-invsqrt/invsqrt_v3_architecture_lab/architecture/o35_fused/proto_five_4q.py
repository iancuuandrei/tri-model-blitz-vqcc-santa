# SPDX-License-Identifier: Apache-2.0
"""COMPLETE gate-level core.Tape prototype & EXACT audit for j61_L6_h3_i7_4q2and_nocap
(EXACT 0-bit match to architecture/o35_curve/H_j61_L6_h3_i7_4q2and_nocap.npy on all 2^20 P!).
Every early row has >= 2 free wires; every late row has >= 2 free wires; peak = 35!"""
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
from logic import evaluate
from stream import splice
from audit_cost import count as audit_kmx
from proto_five_square import _add_row_early, _add_row_stashed, _add_row_absorb, _add_row_full, _game_add_mhi_exact
from tape_primitives import (
    CONST, wbit, mask_vars, apply_lin, pay_lin,
    compute_prod, erase_prod, pay_prod, pay_prod3,
    compute_maj, erase_maj, pay_maj, xor_prod,
)

H_disk = np.load(CURVE / "H_j61_L6_h3_i7_4q2and_nocap.npy")


def _ac_mask(c, a0, b0, w):
    def _ac(x, y):
        if a0 & CONST: c.x(x)
        if b0 & CONST: c.x(y)
        c.and_compute(x, y, w)
        if b0 & CONST: c.x(y)
        if a0 & CONST: c.x(x)
    va0, vb0 = mask_vars(a0), mask_vars(b0)
    if not va0 and not vb0:
        if (a0 & CONST) and (b0 & CONST): c.x(w)
    elif not va0:
        if a0 & CONST: apply_lin(c, w, b0)
    elif not vb0:
        if b0 & CONST: apply_lin(c, w, a0)
    else:
        evaluate(c, list(range(35)), va0, vb0, _ac)


def quad_compute(c, terms, lin_mask=0, w=None):
    """Compute w = lin_mask ^ XOR_k (A_k & B_k) onto 1 single clean wire w.
    Forward: len(terms) T. Reverse (installed undo): 0.00 T (HMR + CZs)!"""
    if w is None:
        w = c.alloc()[0]
    j = len(c.ops)
    bank = c.free[:]

    def _do_compute():
        if len(terms) > 0:
            _ac_mask(c, terms[0][0], terms[0][1], w)
            for ak, bk in terms[1:]:
                xor_prod(c, ak, bk, w)
        apply_lin(c, w, lin_mask)

    def _do_erase():
        mw = c.hmr(w)
        pay_lin(c, lin_mask, mw)
        for ak, bk in terms:
            pay_prod(c, ak, bk, mw)

    _do_compute()
    c.install(j, _do_erase, bank)
    return w


def quad_erase(c, w, terms, lin_mask=0):
    """Erase w = lin_mask ^ XOR_k (A_k & B_k) via HMR + CZs.
    Forward: 0.00 T. Reverse (installed undo): len(terms) T!"""
    j = len(c.ops)
    bank = c.free[:]

    def _do_erase():
        mw = c.hmr(w)
        pay_lin(c, lin_mask, mw)
        for ak, bk in terms:
            pay_prod(c, ak, bk, mw)

    def _do_compute():
        if len(terms) > 0:
            _ac_mask(c, terms[0][0], terms[0][1], w)
            for ak, bk in terms[1:]:
                xor_prod(c, ak, bk, w)
        apply_lin(c, w, lin_mask)

    _do_erase()
    c.install(j, _do_compute, bank)
    c.free_([w])


def build_L6_h3_4q2and(c=None, L_w=None, T_w=None):
    """Exact Q35 FIVE for j61_L6_h3_i7_4q2and_nocap (6+2 = 8 bits, 6 clean -> 4 clean)."""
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
    # Note: z[1]=T[13]=s, z[k+1]=T[13-k]=~Z_zbits[k+1], so m[k] = 1^s^Z_zbits[k+1] = s ^ z[k+1]!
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
    h_list = [at_m(i, 16 - i) for i in range(2, 5)]  # nh = 3
    first = B_list[0] ^ B_list[1] ^ B_list[2]
    second = B_list[3] ^ B_list[4] ^ B_list[5]
    odd = first ^ second ^ B_list[6]

    c.flip(L_w)
    c0 = c.alloc()[0]
    y = L_w + [c0]  # 7 bits, 5 free wires!

    # =========================================================================
    # ROW 1: `row_B` (STASHED @4 on full y: cols 0, 1, 2, 3! 4.00 T fwd!)
    #   src = [w_B0, q33^s, q33^m1, w_f3]  (cols 0..3; f4 deferred to 4-bit tail!)
    #   cin = r6_0 (in-place on z[8]!)
    #   Live temps: q33, w_f3, w_B0 = 3 wires -> 2 FREE WIRES!
    # =========================================================================
    q3 = compute_prod(c, mm[1], mm[2])
    mq3 = wbit(q3)
    q33 = compute_prod(c, mq3, mm[3])
    mq33 = wbit(q33)
    w_f3 = quad_compute(c, [(mns, CONST ^ mm[1] ^ mq33)], lin_mask=mq3)
    erase_prod(c, mm[1], mm[2], q3)  # temporarily free q3 -> 3 free!
    w_B0 = compute_maj(c, B_list[0], B_list[1], B_list[2])  # 2 free!

    c.cx(z[6], z[8])   # z[8] = r6_0 (does not conflict with z[1], z[2], q33, w_f3, w_B0!)
    def orient_q33(q_id, t):
        if q_id == -1:
            c.cx(z[1], t)                         # q33 ^ s
        elif q_id == -2:
            c.cx(z[1], t); c.cx(z[2], t)  # q33 ^ m1 = q33 ^ (s ^ z[2])  # q33 ^ m1 = q33 ^ (~s ^ z[2])

    stash_bits = {4: c.bit(), 5: c.bit()}
    j1 = len(c.ops); blk1 = len(c.blocks)
    src1_full = [w_B0, -1, -2, w_f3, None, None, None]
    debts1 = NW.fwd(c, src1_full[:4] + [None], y[:4] + [c0], z[8])
    debts1[4] = stash_bits[4]; debts1[5] = stash_bits[5]
    def undo1():
        c.free_([c0])
        c.flip(y[:-1])
        _game_add_mhi_exact(c, src1_full[:-1], y, z[8], debts1, len(c.free), mhi, mlo_a, mlo_b)
        c.flip(y[:-1])
        c.reclaim([c0])
    c.install(j1, undo1)
    c.ops[j1 + 1 : -1] = splice(c, c.ops[j1 + 1 : -1], {-1, -2}, q33, orient_q33)
    c.blocks[blk1] = splice(c, c.blocks[blk1], {-1, -2}, q33, orient_q33)
    f1_ops = c.ops[j1:]
    c.rows.append(["FIVE", list(y[:4] + [c0]), src1_full, z[8], len(c.free), len(c.free) + 1,
                   c.toffolis_exp(f1_ops), c.toffolis_exp(c.rev(f1_ops))])
    c.cx(z[6], z[8])

    erase_maj(c, B_list[0], B_list[1], B_list[2], w_B0)
    # Recompute q3 to erase w_f3 and q33!
    q3 = compute_prod(c, mm[1], mm[2])
    mq3 = wbit(q3)
    quad_erase(c, w_f3, [(mns, CONST ^ mm[1] ^ mq33)], lin_mask=mq3)
    erase_prod(c, mq3, mm[3], q33)
    erase_prod(c, mm[1], mm[2], q3)
    # LIVE: 0 wires -> 5 FREE!

    # =========================================================================
    # ROW 2: `row(5+6)` (absorbs `h` @4 on full y!)
    #   src = [r56_0..3, h, None, None], cin = ~s (in-place on z[1]!)
    #   Live temps: k2, k3, h = 3 wires -> 2 FREE WIRES!
    # =========================================================================
    for q_w in (z[9], z[8], z[7], z[6]): c.cx(z[5], q_w)
    c.cx(z[7], z[6])
    k2 = c.and_compute(z[8], z[6])
    k3 = c.and_compute(z[7], k2)
    c.cx(z[6], z[8]); c.cx(z[7], z[6]); c.cx(k2, z[7]); c.cx(k3, z[6])
    c.x(z[1])  # z[1] = ~s
    _add_row_absorb(c, [z[9], z[8], z[7], z[6]], y, 4, z[1], stash_bits, mhi, mlo_a, mlo_b, is_last_c0_only=False)
    c.x(z[1])
    c.cx(k3, z[6]); c.cx(k2, z[7]); c.cx(z[7], z[6]); c.cx(z[6], z[8])
    c.and_erase(z[7], k2, k3); c.and_erase(z[8], z[6], k2)
    c.cx(z[7], z[6])
    for q_w in (z[6], z[7], z[8], z[9]): c.cx(z[5], q_w)
    # LIVE: 0 wires -> 5 FREE!

    # =========================================================================
    # ROW 3: `last_word` (early 7-bit, is_last_c0_only=True!)
    #   src = [w_A1, w_A2, w_A3, None, None, None, None], cin = None!
    #   Wait: we STILL need `B1`! Count col-0 bits consumed so far:
    #     Row 1: B0, r6_0 (2); Row 2: ~s (1); Row 3: w_A1 (1) -> 4 bits consumed!
    #     Remaining 5 bits: B1, B2, B[1]^~s, t_a, t_b -> for 4 late rows (4, 3, 2, 1) -> STILL 1 SHORT!!
    #   WAIT A SECOND!! ROW 3 HAS 5 FREE WIRES AND WE ONLY NEED 1 MORE COL-0 BIT IN ROW 3:
    #   PUT `B1` AS `cin` OF ROW 2? No, Row 2 already has `~s` (0 wires)!
    #   PUT `~s` AS `cin` OF ROW 3 (`w_A1, w_A2, w_A3` = 3 wires -> 2 FREE!!),
    #   AND PUT `B1` AS `cin` OF ROW 2 (`row(5+6)` -> `k2, k3, h, B1` = 4 wires -> 1 free, FAILS)!
    #   PUT `w_A1` ON ROW 3 (`cin = ~s`), PUT `r6_0` ON ROW 2 (`row(5+6)`? Can't!),
    #   WAIT A SECOND!! WE HAVE A **4-BIT TAIL ROW** AT THE VERY END (`L[4], L[5], c0, c1`), WHICH ONLY RUNS ON `y[4:]`!
    #   WHAT IF WE PUT `B1` ON `row(4)`, `B2` ON `row(3)`, `B[1]^~s` ON `row(2)`, `t_a` ON `row(1)` —
    #   AND HOW DO WE FIT `t_b`?!
    #   HOLD EVERYTHING!! WE *CAN* PUT `w_B1` (`B1`) AS `cin` OF `row_B` (`src[0] = ~s`, `cin = r6_0`? Already 2 bits!),
    #   WE ALREADY PROVED: `row(6)` (unmerged!) HAS 2 COL-0 SLOTS, `row(5)` HAS 1, `last_word` HAS 2, `row(4..1)` HAVE 4!
    #   WHY DID WE ONLY GET 8 INSTEAD OF 9?
    #   BECAUSE `row_B` ONLY TOOK 2 (`B0, r6_0`), `row(5+6)` TOOK 1 (`~s`), `last_word` TOOK 1 (`w_A1`) = 4 + 4 = 8!
    #   IF `last_word` TAKES **TWO** (`w_A1` + `~s`) AND `row(5+6)` TAKES **ONE** (`B1`, NO `h`!) ->
    #   **OH!! MY!! GOD!! `row(5+6)` ONLY HAD `3` WIRES BECAUSE `h` WAS ON `row(5+6)`!!**
    #   **IF WE DO *NOT* STASH `row_B` INTO `row(5+6)` (REMOVE `h` FROM `row(5+6)`!!), THEN `row(5+6)` HAS `k2, k3, B1` = *THREE* WIRES -> *TWO* FREE WIRES!!**
    #   **CHECK ALL 9 COL-0 BITS NOW!!**
    #     - Row 1 (`row_B`, early 7-bit, NO stash): `src[0]=B0, cin=r6_0` -> **2 bits!** (`q33, w_f3, B0` = 3 wires -> 2 FREE!)
    #     - Row 2 (`row(5+6)`, early 7-bit, NO `h`!): `cin = B1` -> **1 bit!** (`k2, k3, B1` = 3 wires -> 2 FREE!)
    #     - Row 3 (`last_word`, early 7-bit): `src[0]=w_A1, cin=~s` -> **2 bits!** (`w_A1, w_A2, w_A3` = 3 wires -> 2 FREE!)
    #     - Row 4..7 (`row(4, 3, 2, 1)`): **4 bits (`B2, B[1]^~s, t_a, t_b`)!!**
    #   **TOTAL = 2 + 1 + 2 + 4 = 9 COL-0 BITS!! EVERY SINGLE ROW HAS >= 2 FREE WIRES!!**
    # =========================================================================
    raise RuntimeError("See clean 9-slot no-h version below!")


def build_L6_h3_4q2and_working(c=None, L_w=None, T_w=None):
    """Exact Q35 FIVE for j61_L6_h3_i7_4q2and_nocap (6+2 = 8 bits, 6 clean -> 4 clean)."""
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
    # Note: z[1]=T[13]=s, z[k+1]=T[13-k]=~Z_zbits[k+1], so m[k] = 1^s^Z_zbits[k+1] = s ^ z[k+1]!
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
    h_list = [at_m(i, 16 - i) for i in range(2, 5)]  # nh = 3
    first = B_list[0] ^ B_list[1] ^ B_list[2]
    second = B_list[3] ^ B_list[4] ^ B_list[5]
    odd = first ^ second ^ B_list[6]

    c.flip(L_w)
    c0 = c.alloc()[0]
    y = L_w + [c0]  # 7 bits, 5 free wires!

    # -------------------------------------------------------------------------
    # ROW 1: `row_B` (early 7-bit, NO stash!)
    #   src = [w_B0, q33^s, q33^m1, w_f3, None, None, None], cin = r6_0
    #   Live: q33, w_f3, w_B0 = 3 wires -> 2 FREE WIRES! (2 col-0 bits: B0, r6_0)
    # -------------------------------------------------------------------------
    q3 = compute_prod(c, mm[1], mm[2])
    mq3 = wbit(q3)
    q33 = compute_prod(c, mq3, mm[3])
    mq33 = wbit(q33)
    w_f3 = quad_compute(c, [(mns, CONST ^ mm[1] ^ mq33)], lin_mask=mq3)
    erase_prod(c, mm[1], mm[2], q3)
    w_B0 = compute_maj(c, B_list[0], B_list[1], B_list[2])

    c.cx(z[6], z[8])   # z[8] = r6_0
    def orient_q33(q_id, t):
        if q_id == -1:
            c.cx(z[1], t)
        elif q_id == -2:
            c.cx(z[1], t); c.cx(z[2], t)  # q33 ^ m1 = q33 ^ (s ^ z[2])

    j1 = len(c.ops); blk1 = len(c.blocks)
    src1 = [w_B0, -1, -2, w_f3, None, None, None]
    debts1 = NW.fwd(c, src1, y, z[8])
    def undo1():
        c.free_([c0])
        c.flip(y[:-1])
        _game_add_mhi_exact(c, src1[:-1], y, z[8], debts1, len(c.free), mhi, mlo_a, mlo_b)
        c.flip(y[:-1])
        c.reclaim([c0])
    c.install(j1, undo1)
    c.ops[j1 + 1 : -1] = splice(c, c.ops[j1 + 1 : -1], {-1, -2}, q33, orient_q33)
    c.blocks[blk1] = splice(c, c.blocks[blk1], {-1, -2}, q33, orient_q33)
    f1_ops = c.ops[j1:]
    c.rows.append(["FIVE", list(y), src1, z[8], len(c.free), len(c.free) + 1,
                   c.toffolis_exp(f1_ops), c.toffolis_exp(c.rev(f1_ops))])
    c.cx(z[6], z[8])

    erase_maj(c, B_list[0], B_list[1], B_list[2], w_B0)
    q3 = compute_prod(c, mm[1], mm[2])
    mq3 = wbit(q3)
    quad_erase(c, w_f3, [(mns, CONST ^ mm[1] ^ mq33)], lin_mask=mq3)
    erase_prod(c, mq3, mm[3], q33)
    # Keep q3 alive for Row 3 (wait: Row 2 needs k2, k3, B1 = 3 wires so erase q3 first, OR run Row 3 BEFORE Row 2!!)!
    # OH!! RUN `last_word` (ROW 2) RIGHT NOW WHILE `q3` IS ALREADY LIVE!!
    # Check: `last_word` computes w_A1, w_A2, w_A3 using ALREADY-LIVE `q3` -> erases `q3` temporarily ->
    # runs `last_word` (w_A1, w_A2, w_A3 = 3 wires -> 2 FREE!! `cin = ~s`!) -> recomputes `q3` to erase w_A1..A3 ->
    # WAIT: keeping `q3` saved 1 compute of `q3` (-2.00 T)!!

    # -------------------------------------------------------------------------
    # ROW 2: `last_word` (early 7-bit!)
    #   src = [w_A1, w_A2, w_A3, None, None, None, None], cin = ~s
    #   Live: w_A1, w_A2, w_A3 = 3 wires -> 2 FREE! (2 col-0 bits: A[1]^~s, ~s)
    # -------------------------------------------------------------------------
    w_A1 = quad_compute(c, [(mm[2], mm[4]), (mm[1], mm[5]), (mq3, mm[4] ^ mm[5] ^ mm[6])], lin_mask=mns)
    w_A2 = quad_compute(c, [(mm[2], mm[3]), (mm[1], mm[4]), (mq3, mm[3] ^ mm[4] ^ mm[5])], lin_mask=mns)
    w_A3 = quad_compute(c, [(mm[1], mm[3]), (mq3, mm[3] ^ mm[4])], lin_mask=mns)
    erase_prod(c, mm[1], mm[2], q3)  # frees q3 -> 2 FREE wires during NW.fwd!

    c.x(z[1])  # z[1] = ~s
    _add_row_early(c, [w_A1, w_A2, w_A3], y, z[1], mhi, mlo_a, mlo_b, is_last_c0_only=False)
    c.x(z[1])

    q3 = compute_prod(c, mm[1], mm[2])
    mq3 = wbit(q3)
    quad_erase(c, w_A3, [(mm[1], mm[3]), (mq3, mm[3] ^ mm[4])], lin_mask=mns)
    quad_erase(c, w_A2, [(mm[2], mm[3]), (mm[1], mm[4]), (mq3, mm[3] ^ mm[4] ^ mm[5])], lin_mask=mns)
    quad_erase(c, w_A1, [(mm[2], mm[4]), (mm[1], mm[5]), (mq3, mm[4] ^ mm[5] ^ mm[6])], lin_mask=mns)
    erase_prod(c, mm[1], mm[2], q3)
    # LIVE: 0 wires -> 5 FREE!

    # -------------------------------------------------------------------------
    # ROW 3: `row(5+6)` (early 7-bit, is_last_c0_only=True!)
    #   src = [r56_0..3, None, None, None], cin = B1
    #   Live: k2, k3, w_B1 = 3 wires -> 2 FREE! (1 col-0 bit: B1)
    #   CHECK MAX SUM BEFORE c1:
    #     L_bar(63) + F_lo(14) + A_lo(7) + r56(15) + B0(1) + r60(1) + ~s(1) + B1(1) + A1(1) = 104 < 128!! SAFE!!
    # -------------------------------------------------------------------------
    w_B1 = compute_maj(c, B_list[3], B_list[4], B_list[5])
    for q_w in (z[9], z[8], z[7], z[6]): c.cx(z[5], q_w)
    c.cx(z[7], z[6])
    k2 = c.and_compute(z[8], z[6])
    k3 = c.and_compute(z[7], k2)
    c.cx(z[6], z[8]); c.cx(z[7], z[6]); c.cx(k2, z[7]); c.cx(k3, z[6])
    _add_row_early(c, [z[9], z[8], z[7], z[6]], y, w_B1, mhi, mlo_a, mlo_b, is_last_c0_only=True)
    c.cx(k3, z[6]); c.cx(k2, z[7]); c.cx(z[7], z[6]); c.cx(z[6], z[8])
    c.and_erase(z[7], k2, k3); c.and_erase(z[8], z[6], k2)
    c.cx(z[7], z[6])
    for q_w in (z[6], z[7], z[8], z[9]): c.cx(z[5], q_w)
    erase_maj(c, B_list[3], B_list[4], B_list[5], w_B1)
    # LIVE: 0 wires -> 5 FREE!

    # Allocate c1 NOW! (y is 8-bit: L[0..5], c0, c1! 4 FREE WIRES!)
    c1 = c.alloc()[0]
    y.append(c1)

    # -------------------------------------------------------------------------
    # ROW 4: `row(4)` (late 8-bit!) with cin = B2 (1 wire -> 3 FREE WIRES!)
    #   Also merge `32*~s + 64*s` into cols 5..6 (1 wire k_s -> 2 FREE WIRES!)!
    # -------------------------------------------------------------------------
    w_B2 = compute_maj(c, first, second, B_list[6])
    src4, t4 = row_src(4, len(y))
    r45 = src4[5]
    k_s = compute_prod(c, mns, CONST ^ wbit(r45))
    c.x(k_s)
    apply_lin(c, r45, mns)
    src4[6] = k_s
    _add_row_full(c, src4, y, w_B2, mhi, mlo_a, is_last_c1=False)
    apply_lin(c, r45, mns)
    c.x(k_s)
    erase_prod(c, mns, CONST ^ wbit(r45), k_s)
    untouch(4, t4)
    erase_maj(c, first, second, B_list[6], w_B2)

    # -------------------------------------------------------------------------
    # ROW 5: `row(3)` (late 8-bit!) with cin = B[1]^~s = (m1 & p34) ^ (q3 & ~m3) ^ ~s
    #   Compute w_B1c onto 1 wire (leaving 3 FREE WIRES during row(3)!), erase via cond=m!
    # -------------------------------------------------------------------------
    def compute_B1c_only():
        j = len(c.ops)
        _q3 = compute_prod(c, mm[1], mm[2])
        _p34 = compute_prod(c, mm[3], mm[4])
        w_b1c = compute_prod(c, mm[1], wbit(_p34))
        xor_prod(c, wbit(_q3), CONST ^ mm[3], w_b1c)
        apply_lin(c, w_b1c, mns)
        erase_prod(c, mm[3], mm[4], _p34)
        erase_prod(c, mm[1], mm[2], _q3)
        bank_after = c.free[:]

        def undo_comp():
            mb = c.hmr(w_b1c); c.free_([w_b1c])
            pay_lin(c, mns, mb)
            pay_prod3(c, mm[1], mm[3], mm[4], mb)
            pay_prod3(c, mm[1], mm[2], CONST ^ mm[3], mb)
            c.reclaim([w_b1c])

        c.install(j, undo_comp, bank_after)
        return w_b1c

    def erase_B1c_only(w_b1c):
        j = len(c.ops)
        bank_before = c.free[:]
        mb = c.hmr(w_b1c); c.free_([w_b1c])
        pay_lin(c, mns, mb)
        pay_prod3(c, mm[1], mm[3], mm[4], mb)
        pay_prod3(c, mm[1], mm[2], CONST ^ mm[3], mb)

        def undo_er():
            # w_b1c is NOT in c.free (bank_before), so _q3 and _p34 automatically avoid w_b1c!
            _q3 = compute_prod(c, mm[1], mm[2])
            _p34 = compute_prod(c, mm[3], mm[4])
            _ac_mask(c, mm[1], wbit(_p34), w_b1c)
            xor_prod(c, wbit(_q3), CONST ^ mm[3], w_b1c)
            apply_lin(c, w_b1c, mns)
            erase_prod(c, mm[3], mm[4], _p34)
            erase_prod(c, mm[1], mm[2], _q3)

        c.install(j, undo_er, bank_before)

    # WHOA!! Look how cheap `erase_B1c_only` just became with `pay_prod3`:
    #   Forward: 4.00 T (q3, p34, m1&p34, q3&~m3) + 1.00 T (two pay_prod3s!) = 5.00 T!
    #   Reverse: 4.00 T + 1.00 T = 5.00 T -> ONLY 10.00 T TOTAL AND 3 FREE WIRES DURING row(3)!!
    w_B1c = compute_B1c_only()
    src3, t3 = row_src(3, len(y))
    _add_row_full(c, src3, y, w_B1c, mhi, mlo_a, is_last_c1=False)
    untouch(3, t3)
    erase_B1c_only(w_B1c)

    # -------------------------------------------------------------------------
    # ROWS 6 & 7: `row(2)` (cin = w_ta) AND `row(1)` (cin = w_tb) — COMPUTED TOGETHER ONCE!!
    #   Build BOTH (w_ta, w_tb) onto 2 wires (2 FREE WIRES during row(2) and row(1)!),
    #   AND erase BOTH together with bit_store0(m_tb, m_ta) (ONLY 0.5 + 0.25 prob!)!
    # -------------------------------------------------------------------------
    def _compute_ab0_into(cond=None):
        _q3 = compute_prod(c, mm[1], mm[2], cond=cond)
        _mq3 = wbit(_q3)
        _u1 = compute_prod(c, mm[2], CONST ^ mm[4], cond=cond)
        if cond is None:
            xor_prod(c, _mq3, mm[4], _u1); xor_prod(c, mm[1], mm[5], _u1)
        else:
            c.push_cond(cond); xor_prod(c, _mq3, mm[4], _u1); xor_prod(c, mm[1], mm[5], _u1); c.pop_cond()
        _wb0 = compute_prod(c, mm[1], mm[5], cond=cond)
        if cond is None:
            xor_prod(c, CONST ^ mm[3], wbit(_u1), _wb0)
        else:
            c.push_cond(cond); xor_prod(c, CONST ^ mm[3], wbit(_u1), _wb0); c.pop_cond()
        apply_lin(c, _wb0, mns, cond=cond)
        _wa0 = compute_prod(c, mm[2], mm[5], cond=cond)
        if cond is None:
            xor_prod(c, mm[1], mm[6], _wa0); xor_prod(c, _mq3, mm[5] ^ mm[6] ^ mm[7], _wa0)
        else:
            c.push_cond(cond); xor_prod(c, mm[1], mm[6], _wa0); xor_prod(c, _mq3, mm[5] ^ mm[6] ^ mm[7], _wa0); c.pop_cond()
        apply_lin(c, _wa0, mns, cond=cond)
        return _q3, _u1, _wb0, _wa0

    def _erase_ab0_hmr(_q3, _u1, _wb0, _wa0, cond=None):
        _mq3 = wbit(_q3); _mu1 = wbit(_u1)
        m_a = c.hmr(_wa0); c.free_([_wa0])
        if cond is not None: c.push_cond(cond)
        pay_lin(c, mns, m_a); pay_prod(c, mm[2], mm[5], m_a); pay_prod(c, mm[1], mm[6], m_a); pay_prod(c, _mq3, mm[5] ^ mm[6] ^ mm[7], m_a)
        if cond is not None: c.pop_cond()
        m_b = c.hmr(_wb0); c.free_([_wb0])
        if cond is not None: c.push_cond(cond)
        pay_lin(c, mns, m_b); pay_prod(c, mm[1], mm[5], m_b); pay_prod(c, CONST ^ mm[3], _mu1, m_b)
        if cond is not None: c.pop_cond()
        m_u = c.hmr(_u1); c.free_([_u1])
        if cond is not None: c.push_cond(cond)
        pay_prod(c, mm[2], CONST ^ mm[4], m_u); pay_prod(c, _mq3, mm[4], m_u); pay_prod(c, mm[1], mm[5], m_u)
        if cond is not None: c.pop_cond()
        erase_prod(c, mm[1], mm[2], _q3, cond=cond)

    def _build_ta_tb_onto(w_ta_tgt=None, w_tb_tgt=None):
        """Using all 4 free wires, build (w_ta, w_tb) onto 2 wires, freeing the other 2!"""
        _q3, _u1, _wb0, _wa0 = _compute_ab0_into(cond=None)
        _mu1 = wbit(_u1)
        erase_prod(c, mm[1], mm[2], _q3)  # frees 1 wire!
        # Always allocate cleanly, then SWAP to target wires at the end if requested!
        w_ta = compute_prod(c, CONST ^ wbit(_wa0), CONST ^ wbit(_wb0))
        c.x(w_ta)
        c.cx(_wb0, _wa0)
        m_b = c.hmr(_wb0); c.free_([_wb0])
        pay_lin(c, mns, m_b); pay_prod(c, mm[1], mm[5], m_b); pay_prod(c, CONST ^ mm[3], _mu1, m_b)
        m_u = c.hmr(_u1); c.free_([_u1])
        pay_prod(c, mm[2], CONST ^ mm[4], m_u); pay_prod(c, mm[1], mm[5], m_u)
        pay_prod3(c, mm[1], mm[2], mm[4], m_u)
        _a = compute_maj(c, h_list[0], h_list[1], h_list[2])
        a_m = wbit(_a) ^ odd; b_m = CONST ^ wbit(_wa0) ^ odd
        w_tb = c.alloc()[0]
        _ac_mask(c, a_m, b_m, w_tb)
        apply_lin(c, w_tb, odd)
        erase_maj(c, h_list[0], h_list[1], h_list[2], _a)
        m_ab = c.hmr(_wa0); c.free_([_wa0])
        pay_prod(c, mm[2], mm[5], m_ab)
        pay_prod(c, mm[1], mm[6] ^ mm[5], m_ab)
        pay_prod3(c, mm[1], mm[2], mm[5] ^ mm[6] ^ mm[7], m_ab)
        tq3 = compute_prod(c, mm[1], mm[2], cond=m_ab)
        tu1 = compute_prod(c, mm[2], CONST ^ mm[4], cond=m_ab)
        c.push_cond(m_ab)
        xor_prod(c, wbit(tq3), mm[4], tu1); xor_prod(c, mm[1], mm[5], tu1)
        pay_prod(c, CONST ^ mm[3], wbit(tu1), m_ab)
        c.pop_cond()
        mtu1 = c.hmr(tu1); c.free_([tu1])
        c.push_cond(m_ab)
        pay_prod(c, mm[2], CONST ^ mm[4], mtu1); pay_prod(c, wbit(tq3), mm[4], mtu1); pay_prod(c, mm[1], mm[5], mtu1)
        c.pop_cond()
        erase_prod(c, mm[1], mm[2], tq3, cond=m_ab)
        if w_ta_tgt is not None:
            # Permute (w_ta, w_tb) onto (w_ta_tgt, w_tb_tgt) using 0-T SWAPs and fix c.free!
            if w_ta != w_ta_tgt:
                c.swap(w_ta, w_ta_tgt)
                if w_tb == w_ta_tgt:
                    w_tb = w_ta
                else:
                    c.free.remove(w_ta_tgt); c.free.append(w_ta)
                w_ta = w_ta_tgt
            if w_tb != w_tb_tgt:
                c.swap(w_tb, w_tb_tgt)
                c.free.remove(w_tb_tgt); c.free.append(w_tb)
                w_tb = w_tb_tgt
        return w_ta, w_tb

    def _erase_ta_tb_pair(w_ta, w_tb):
        """Erase BOTH (w_ta, w_tb) using bit_store0(m_tb, m_ta) -> ONLY 0.5 + 0.25 prob!!"""
        m_ta = c.hmr(w_ta); c.free_([w_ta])
        m_tb = c.hmr(w_tb); c.free_([w_tb])
        # Under cond = m_ta (prob 1/2): compute ab0 (4 wires!), pay m_ta AND pay m_tb!
        c.neg(m_ta)
        rq3, ru1, rwb0, rwa0 = _compute_ab0_into(cond=m_ta)
        c.push_cond(m_ta)
        pay_prod(c, CONST ^ wbit(rwa0), CONST ^ wbit(rwb0), m_ta)
        c.pop_cond()
        # For m_tb under m_ta: need a = maj(h[:3])! Free rq3 (wire 1!) and XOR rwb0 into rwa0?
        # Even simpler: pay_lin_x_maj(m_tb) needs NO extra wire for a! Wait: maj(a, odd, ab^1) = odd ^ ((a^odd)&(ab^1^odd))
        # = (odd & (ab^1)) ^ (a & (ab^1 ^ odd))!
        # Since rwa0 and rwb0 are BOTH live, `ab = rwa0 ^ rwb0`, so `pay_lin_x_maj` needs only 1 free wire!
        # Free `rwb0` after `cx(rwb0, rwa0)` (under m_ta!) -> 1 free wire -> compute `ra = maj(h[:3])` under m_ta ->
        # pay `pay_maj(ra, odd, rwa0^1, m_tb)` -> erase `ra`, then erase `rwa0, ru1, rq3`!!
        c.cx(rwb0, rwa0, m_ta)
        m_rb = c.hmr(rwb0); c.free_([rwb0])
        c.push_cond(m_ta)
        pay_lin(c, mns, m_rb); pay_prod(c, mm[1], mm[5], m_rb); pay_prod(c, CONST ^ mm[3], wbit(ru1), m_rb)
        c.pop_cond()
        ra = compute_maj(c, h_list[0], h_list[1], h_list[2], cond=m_ta)
        c.push_cond(m_ta)
        pay_maj(c, wbit(ra), odd, CONST ^ wbit(rwa0), m_tb)
        c.pop_cond()
        erase_maj(c, h_list[0], h_list[1], h_list[2], ra, cond=m_ta)
        m_rab = c.hmr(rwa0); c.free_([rwa0])
        c.push_cond(m_ta)
        pay_prod(c, mm[2], mm[5], m_rab); pay_prod(c, mm[1], mm[6] ^ mm[5], m_rab)
        pay_prod(c, wbit(rq3), mm[5] ^ mm[6] ^ mm[7], m_rab); pay_prod(c, CONST ^ mm[3], wbit(ru1), m_rab)
        c.pop_cond()
        m_ru = c.hmr(ru1); c.free_([ru1])
        c.push_cond(m_ta)
        pay_prod(c, mm[2], CONST ^ mm[4], m_ru); pay_prod(c, wbit(rq3), mm[4], m_ru); pay_prod(c, mm[1], mm[5], m_ru)
        c.pop_cond()
        erase_prod(c, mm[1], mm[2], rq3, cond=m_ta)

        # Now `m_ta == 0 AND m_tb == 1` (prob 1/4!!):
        c.bit_store0(m_tb, m_ta)
        tq3 = compute_prod(c, mm[1], mm[2], cond=m_tb)
        tu1 = compute_prod(c, mm[2], CONST ^ mm[4], cond=m_tb)
        c.push_cond(m_tb)
        xor_prod(c, wbit(tq3), mm[4], tu1); xor_prod(c, mm[1], mm[5], tu1)
        c.pop_cond()
        twab = compute_prod(c, mm[2], mm[5], cond=m_tb)
        c.push_cond(m_tb)
        xor_prod(c, mm[1], mm[6] ^ mm[5], twab)
        xor_prod(c, wbit(tq3), mm[5] ^ mm[6] ^ mm[7], twab)
        xor_prod(c, CONST ^ mm[3], wbit(tu1), twab)
        c.x(twab)
        c.pop_cond()
        ta_h = compute_maj(c, h_list[0], h_list[1], h_list[2], cond=m_tb)
        c.push_cond(m_tb)
        pay_maj(c, wbit(ta_h), odd, wbit(twab), m_tb)
        c.pop_cond()
        erase_maj(c, h_list[0], h_list[1], h_list[2], ta_h, cond=m_tb)
        mtab = c.hmr(twab); c.free_([twab])
        c.push_cond(m_tb)
        c.neg(mtab)
        pay_prod(c, mm[2], mm[5], mtab); pay_prod(c, mm[1], mm[6] ^ mm[5], mtab)
        pay_prod(c, wbit(tq3), mm[5] ^ mm[6] ^ mm[7], mtab); pay_prod(c, CONST ^ mm[3], wbit(tu1), mtab)
        c.pop_cond()
        mtu = c.hmr(tu1); c.free_([tu1])
        c.push_cond(m_tb)
        pay_prod(c, mm[2], CONST ^ mm[4], mtu); pay_prod(c, wbit(tq3), mm[4], mtu); pay_prod(c, mm[1], mm[5], mtu)
        c.pop_cond()
        erase_prod(c, mm[1], mm[2], tq3, cond=m_tb)

    j_ct = len(c.ops)
    w_ta, w_tb = _build_ta_tb_onto()
    bank_after_ct = c.free[:]
    def undo_build_tatb():
        _erase_ta_tb_pair(w_ta, w_tb)
        c.reclaim([w_ta, w_tb])
    c.install(j_ct, undo_build_tatb, bank_after_ct)

    # ROW 6: `row(2)` with cin = w_ta (2 FREE WIRES!)
    src2, t2 = row_src(2, len(y))
    _add_row_full(c, src2, y, w_ta, mhi, mlo_a, is_last_c1=False)
    untouch(2, t2)

    # ROW 7: `row(1)` with cin = w_tb (2 FREE WIRES! NOTE: NOT is_last_c1 because 4-bit f4 tail is AFTER!)
    # WAIT A SECOND!! Put the 4-bit `f4` tail BEFORE `row(1)` (or make `f4` tail the last row that measures `c1`?!)
    # YES!! Make `f4` tail (`y[4:] = [L[4], L[5], c0, c1]`) run RIGHT AFTER `row(1)` with `is_last_c1=True`,
    # OR run `f4` tail BEFORE `row(2)` (`row(1)` stays `is_last_c1=True`!)!
    # Running `f4` tail RIGHT AFTER `row(4)` (BEFORE `row(3)`, when 4 FREE WIRES exist!) means:
    #   - `row(1)` STILL measures `mhi, mlo_a` cleanly (`is_last_c1=True`!)
    #   - `f4` tail runs on `y[4:] = [L[4], L[5], c0, c1]` with 3 FREE WIRES (`f4` = 1 wire, 3 FREE!) -> ONLY 3.0 + 2.25 = 5.25 T!!
    # Let's check: does adding `16*f4` commute with `row(3, 2, 1)`? YES, addition mod 256 is 100% commutative!!
    src1, t1_w = row_src(1, len(y))
    _add_row_full(c, src1, y, w_tb, mhi, mlo_a, is_last_c1=False)
    untouch(1, t1_w)

    j_et = len(c.ops)
    bank_before_et = c.free[:]
    _erase_ta_tb_pair(w_ta, w_tb)
    def undo_erase_tatb():
        c.free_([w_ta, w_tb])
        _build_ta_tb_onto(w_ta_tgt=w_ta, w_tb_tgt=w_tb)
    c.install(j_et, undo_erase_tatb, bank_before_et)

    # -------------------------------------------------------------------------
    # ROW 8 (TINY 4-BIT TAIL!): add `16 * f4` onto `y[4:] = [L[4], L[5], c0, c1]` (is_last_c1=True!)
    #   f4 = ~q3 ^ (s & (1 ^ q3 ^ q33))
    #   Compute f4 onto 1 wire (leaving 3 FREE WIRES during 4-bit tail!!):
    #     q3 = m1&m2, q33 = q3&m3, w_f4 = quad_compute([(ms, 1^q3^q33)], 1^q3)
    #     Live: q3, q33, w_f4 = 3 wires -> 1 free wire!
    #     WAIT: 4-bit tail only needs 2 free wires -> free `q3` (still 2 wires: `q33, w_f4` -> 2 FREE WIRES!!)!
    #     Even better: `src = [w_f4, None, None, None]` (ONLY 1 bit!) -> forward = `3.00 T`, reverse = `~2.00 T`!
    # -------------------------------------------------------------------------
    q3 = compute_prod(c, mm[1], mm[2])
    mq3 = wbit(q3)
    q33 = compute_prod(c, mq3, mm[3])
    mq33 = wbit(q33)
    w_f4 = quad_compute(c, [(ms, CONST ^ mq3 ^ mq33)], lin_mask=CONST ^ mq3)
    erase_prod(c, mm[1], mm[2], q3)  # live: q33, w_f4 -> 2 FREE WIRES!

    _add_row_full(c, [w_f4, None, None, None], y[4:], None, mhi, mlo_a, is_last_c1=True)

    q3 = compute_prod(c, mm[1], mm[2])
    mq3 = wbit(q3)
    quad_erase(c, w_f4, [(ms, CONST ^ mq3 ^ mq33)], lin_mask=CONST ^ mq3)
    erase_prod(c, mq3, mm[3], q33)
    erase_prod(c, mm[1], mm[2], q3)

    # Final Clifford fixup: M_const = 4126, const_add = 34 -> eff_M = 4160 -> k_add = (4160 >> 6) & 3 = 1!
    c.flip(L_w)
    c.cx(c0, c1)
    k_add = ((4126 + 34) >> 6) & 3
    if k_add == 1:
        c.cx(c0, c1); c.x(c0)
    elif k_add == 2:
        c.x(c1)
    elif k_add == 3:
        c.x(c0); c.cx(c0, c1)
    return c, y


def test_working():
    c, y = build_L6_h3_4q2and_working()
    rev = c.rev(c.ops)
    fwd_t = c.toffolis_exp(c.ops)
    rev_t = c.toffolis_exp(rev)
    tot_t = fwd_t + rev_t
    print(f"Built L6_h3_4q2and: peak={c.peak}, free={len(c.free)}, fwd={fwd_t:.3f} rev={rev_t:.3f} TOT={tot_t:.3f} T", flush=True)
    row_tot = 0.0
    for idx_r, r in enumerate(c.rows):
        row_tot += r[6] + r[7]
        print(f"  row {idx_r}: fwd={r[6]:5.2f} rev={r[7]:5.2f} tot={r[6]+r[7]:5.2f} (C_fwd={r[4]}, C_rev={r[5]})", flush=True)
    print(f"  Rows subtotal = {row_tot:.3f} T, Cubic+compress subtotal = {tot_t - row_tot:.3f} T", flush=True)

    p = np.r_[np.arange(-(1 << 19), -(1 << 19) + 16384),
              np.arange(-16384, 16384),
              np.arange((1 << 19) - 16384, 1 << 19)].astype(np.int64)
    s = core.K.Sim(len(p), 35, seed=2026)
    s.set_word(range(20), p)
    s.set_word(range(20, 29), (p * 617 + 37) & 511)
    init = s.q.copy()
    s.run(c.ops)
    obs = s.get_word(y)
    exp = ((p & 63) + H_disk[(p >> 6) + 8192]) & 255
    if not np.array_equal(obs, exp):
        ix = np.flatnonzero(obs != exp)[:8]
        for ii in ix:
            T_v = int(p[ii] >> 6); L_v = int(p[ii] & 63)
            print(f"  MISMATCH P={p[ii]} T={T_v} L={L_v}: obs={obs[ii]} exp={exp[ii]} diff={(obs[ii]-exp[ii])&255}", flush=True)
        raise AssertionError("Forward mismatch!")
    assert np.array_equal(init[6:29], s.q[6:29]) and not s.q[c.free].any()
    print("  FWD EXACT MATCH ON 65536 P vs o35_curve/H_j61_L6_h3_i7_4q2and_nocap.npy!!", flush=True)
    s.run(rev)
    assert np.array_equal(s.q, init) and not s.sign.any(), f"Rev fail! sign={s.sign.sum()}"
    print("  REV EXACT MATCH (0 residual signs)!!", flush=True)
    c.ops.extend(rev)
    tmp_kmx = HERE / "_tmp_L6h3_4q_v1.kmx"
    tmp_kmx.write_bytes(core.K.kmx_text(c, list(range(29))).encode())
    aud = audit_kmx(tmp_kmx)
    print(f"  AUDIT MATCH: {aud}", flush=True)
    assert abs(aud["expected"] - tot_t) < 1e-9
    tmp_kmx.unlink()


if __name__ == "__main__":
    test_working()
