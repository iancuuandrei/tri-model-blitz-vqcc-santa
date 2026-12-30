# SPDX-License-Identifier: Apache-2.0
"""Ultra-compact gate-level core.Tape prototype & EXACT audit for:
  1. j61_L6_h5_4qP2_nocap_ubm1 (L=6, B=14, nh=5, nh1=0, EVEN-U, ZERO col -1 cubic bits, ZERO cap, BUD=151.194 T!)
  2. j61_L6_h6_4qP2_nocap62_ubm1 (L=6, B=14, nh=6, ub=0, ALREADY ON DISK in o35_curve with 500.50 T o35_end!)
Uses ZERO col -1 cubic bits (NO t_c monster!!), ZERO k2/k3/k4, ZERO k_s, stashed y[1:] row_AP (7.25 T)!"""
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
from audit_cost import count as audit_kmx
from screen_v2 import z_bits
from explore_sweet_spots import folded_square_partial_h
from proto_five_square import _add_row_early, _add_row_full, _game_add_mhi_exact
from proto_five_4q import _ac_mask, quad_compute, quad_erase
from tape_primitives import (
    CONST, wbit, apply_lin, pay_lin,
    compute_prod, erase_prod, pay_prod, pay_prod3,
    compute_maj, erase_maj, pay_maj, xor_prod,
)


def make_h_4qP(L=6, nh=5, ub=-1):
    B = 20 - L; half_n = 1 << (B - 1)
    tg = np.arange(-half_n, half_n, dtype=np.int64)
    Zg = z_bits(tg, B)
    z1 = Zg[1]; sgn = 1 - 2 * z1
    m = [None] + [1 - (z1 ^ Zg[k + 1]) for k in range(1, 9)]
    m1, m2, m3, m4, m5, m6 = m[1], m[2], m[3], m[4], m[5], m[6]
    qv = 2 * m1 + m2; p34 = m3 & m4; p35 = m3 & m5
    magP = np.where(qv == 0, 0,
           np.where(qv == 1, 1 + m3 + p34 + p35,
           np.where(qv == 2, 4 + 4*m3 + 2*m4 + m5 + m6 + p34,
                             14 + 8*m3 + 4*m4 + 2*m5 + m6 + p34 + p35)))
    sq, _, _, _ = folded_square_partial_h(Zg, B, 27 - 2 * L, nh, max_i=7)
    H = ((sq + 2 * sgn * magP + ub) & ~1) >> 1
    return H


def build_L6_h5_4qP2(c=None, L_w=None, T_w=None, nh=5, ub=-1):
    """Exact Q35 FIVE for L=6 4qP_2and_nocap62 (nh=5 ub=-1 -> BUD=151.19 T, OR nh=6 ub=0 on disk!)."""
    if c is None:
        c = core.Tape(35)
        c.reclaim(range(22, 29))  # 0..28 live, 29..34 clean (6 free!)
    if L_w is None: L_w = list(range(6))
    if T_w is None: T_w = list(range(6, 20))
    assert len(L_w) == 6 and len(T_w) == 14 and len(c.free) >= 6
    assert (nh == 5 and ub == -1) or (nh == 6 and ub == 0)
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
    h_list = [at_m(i, 16 - i) for i in range(2, 2 + nh)]
    first = B_list[0] ^ B_list[1] ^ B_list[2]
    second = B_list[3] ^ B_list[4] ^ B_list[5]
    odd = first ^ second ^ B_list[6]
    h012 = h_list[0] ^ h_list[1] ^ h_list[2]

    # Constants:
    #   C_sq = 8190 for BOTH nh=5 and nh=6!
    #   K = C_sq + ub + 66:
    #     nh=5, ub=-1 -> K = 8255 (ODD -> nh1=0!), M = 4127, ca = (-4127)%64 = 33
    #       33*s + ~s + 33 = 32*(~s) + 64*s + 2!
    #     nh=6, ub=0  -> K = 8256 (EVEN -> nh1=1!), M = 4128, ca = (-4128)%64 = 32
    #       33*s + ~s + 32 = 32*(~s) + 64*s + 1! (1 at col 0 instead of 2 at col 1!)
    nh1 = (ub == 0)
    M_const = (8190 + ub + 66) // 2
    ca = (-M_const) % 64

    c.flip(L_w)
    c0 = c.alloc()[0]
    y = L_w + [c0]  # 7 bits, 5 free wires!

    # =========================================================================
    # EARLY ROW 1: `row_AP` on `y[1:]` (6-bit! stashed @4 = idx 3 of y[1:]!)
    #   cin (col 1) = q3 ^ ~s (from B_hi col 1! Reuses live `q3` -> 0 extra wires!)
    #   src = [A_P[1]^~s (col 1), A_P[2]^~s (col 2), None (col 3)] -> stashes c_4 in c0!
    #   Live: q3, w_A1, w_A2 = 3 wires -> 2 FREE!
    #   Cost of Row 1: 3.00 + 4.25 = 7.25 T!!
    # =========================================================================
    q3 = compute_prod(c, mm[1], mm[2])
    mq3 = wbit(q3)
    w_A1 = quad_compute(c, [(mm[1], mm[4]), (mq3, mm[4] ^ mm[5])], lin_mask=mns)
    w_A2 = quad_compute(c, [(mm[1], mm[3]), (mq3, mm[3] ^ mm[4])], lin_mask=mns)

    apply_lin(c, q3, mns)  # q3 holds q3 ^ ~s!
    stash_y1 = {3: c.bit(), 4: c.bit()}
    j1 = len(c.ops)
    src1 = [w_A1, w_A2, None, None, None, None]
    debts1 = NW.fwd(c, src1[:3] + [None], y[1:4] + [c0], q3)
    debts1[3] = stash_y1[3]; debts1[4] = stash_y1[4]
    def undo1():
        c.free_([c0])
        c.flip(y[1:-1])
        _game_add_mhi_exact(c, src1[:-1], y[1:], q3, debts1, len(c.free), mhi, mlo_a, mlo_b)
        c.flip(y[1:-1])
        c.reclaim([c0])
    c.install(j1, undo1)
    f1 = c.ops[j1:]
    c.rows.append(["FIVE", list(y[1:4] + [c0]), src1, q3, len(c.free), len(c.free) + 1,
                   c.toffolis_exp(f1), c.toffolis_exp(c.rev(f1))])
    apply_lin(c, q3, mns)

    quad_erase(c, w_A2, [(mm[1], mm[3]), (mq3, mm[3] ^ mm[4])], lin_mask=mns)
    quad_erase(c, w_A1, [(mm[1], mm[4]), (mq3, mm[4] ^ mm[5])], lin_mask=mns)
    # KEEP `q3` ALIVE!! (1 wire -> 4 FREE!)

    # =========================================================================
    # EARLY ROW 2: `row(6)` on full `y` (ABSORBS `h` @4!)
    #   For ub=-1 (+2 at col 1): r6_1 + 1 = (~r6_1)@1 + (r6_1)@2 (via splice on z[7]!),
    #     src = [r6_0, ~r6_1, r6_1, q33^~s, h], cin = None!
    #   For ub=0 (+1 at col 0):
    #     src = [r6_0, r6_1, None, q33^~s, h], cin = ONE!
    #   Live: q3, q33, h = 3 wires -> 2 FREE! ZERO `q3` RECOMPUTE!!
    # =========================================================================
    q33 = compute_prod(c, mq3, mm[3])
    apply_lin(c, q33, mns)  # q33 holds q33 ^ ~s!
    c.cx(z[6], z[8])        # z[8] = r6_0
    c.cx(z[6], z[7])        # z[7] = r6_1

    bank2 = c.free[:]
    j2 = len(c.ops); blk2 = len(c.blocks)
    h2 = c.alloc()[0]
    c.swap(h2, c0)
    if ub == -1:
        src2_fwd = [z[8], -1, -2, q33, h2, None, None]
        src2_rev = [z[8], -1, -2, q33, None, None, None]
        cin2 = None
        debts2 = NW.fwd(c, src2_fwd, y, cin2, reserved={5: stash_y1[4]})
        c.ops.append(("HMR", h2, stash_y1[3]))
        c.free_([h2])
        def undo2():
            c.free_([c0])
            c.flip(y[:-1])
            _game_add_mhi_exact(c, src2_rev[:-1], y, cin2, debts2, len(c.free), mhi, mlo_a, mlo_b)
            c.flip(y[:-1])
            c.reclaim([c0])
        c.install(j2, undo2, bank2)
        c.ops[j2 + 1 : -1] = splice(c, c.ops[j2 + 1 : -1], {-1, -2}, z[7],
                                    lambda q_id, t: c.x(t) if q_id == -1 else None)
        c.blocks[blk2] = splice(c, c.blocks[blk2], {-1, -2}, z[7],
                                lambda q_id, t: c.x(t) if q_id == -1 else None)
    else:
        src2_fwd = [z[8], z[7], None, q33, h2, None, None]
        src2_rev = [z[8], z[7], None, q33, None, None, None]
        cin2 = ONE
        debts2 = NW.fwd(c, src2_fwd, y, cin2, reserved={5: stash_y1[4]})
        c.ops.append(("HMR", h2, stash_y1[3]))
        c.free_([h2])
        def undo2():
            c.free_([c0])
            c.flip(y[:-1])
            _game_add_mhi_exact(c, src2_rev[:-1], y, cin2, debts2, len(c.free), mhi, mlo_a, mlo_b)
            c.flip(y[:-1])
            c.reclaim([c0])
        c.install(j2, undo2, bank2)
    f2 = c.ops[j2:]
    c.rows.append(["FIVE", list(y), src2_fwd, cin2, len(bank2) - 1, len(bank2) + 1,
                   c.toffolis_exp(f2), c.toffolis_exp(c.rev(f2))])

    c.cx(z[6], z[7]); c.cx(z[6], z[8])
    apply_lin(c, q33, mns)
    erase_prod(c, mq3, mm[3], q33)
    # KEEP `q3` ALIVE FOR ROW 3!! (1 wire -> 4 FREE!)

    # =========================================================================
    # EARLY ROW 3: `row_Bhi` on full `y` (early 7-bit, is_last_c0_only=True!)
    #   src = [B0 (col 0), R_P[1]^~s (col 1), m1^~s = ~z[2] (col 2, 0 wires!), q3^~s (col 3)]
    #   Wait: check `m1 ^ ~s`! Remember m1 = s ^ z[2], so `m1 ^ ~s == ~z[2]` (0 wires!!)!
    #   AND compute `w_rp1 = R_P[1]^~s` using ALREADY-LIVE `q3`:
    #     RP1 = ((m2^q3) & p35) ^ (p34 & ((m2^q3) ^ (m2&m5) ^ ((m1^q3)&m6)))
    #     EVEN SIMPLER WITH `q3` ALREADY LIVE (4 FREE WIRES -> 3 WIRES TOTAL DURING COMPUTE!!):
    #       1. `p34 = m3 & m4` (wire 2)
    #       2. `u = (m2^q3) ^ (m2&m5) ^ ((m1^q3)&m6)` (wire 3 — 2 ANDs!)
    #       3. `p35 = m3 & m5` (wire 4)
    #       4. `w_rp1 = ((m2^q3) & p35) ^ (p34 & u) ^ ~s` (wire 5 — 2 ANDs!)
    #       Now erase `p35, u, p34` -> wait: to erase `w_rp1` without keeping `p35, u, p34`,
    #       CHECK `RP1` DIRECTLY BY `m3`:
    #         RP1 = m3 & [ (q1 & m5) ^ (m4 & (q1 ^ (m2&m5) ^ (q2&m6))) ]
    #         Check! Let `v_rp1 = (q1 & m5) ^ (m4 & (q1 ^ (m2&m5) ^ (q2&m6)))`?
    #         NO! Look at `m4 = 0` vs `m4 = 1`:
    #           `m4 = 0`: `q1 & m5`
    #           `m4 = 1`: `q1 ^ (q3 & m5) ^ (q2 & m6)`  (check: q1 ^ (m2&m5) ^ (q1&m5) = q1 ^ (q3&m5)!!
    #           WAIT A SECOND!! CHECK THAT!!
    #           `q1 ^ m2 == q3`, SO `(q1 & m5) ^ (m2 & m5) == q3 & m5`!!
    #           SO AT `m4 = 1`: `RP1 = m3 & (q1 ^ (q3 & m5) ^ (q2 & m6))`!!
    #           AT `m4 = 0`: `RP1 = m3 & (q1 & m5)`!!
    #           THEREFORE `RP1 = m3 & [ (q1 & m5) ^ (m4 & (q1 ^ (m2 & m5) ^ (q2 & m6))) ]`!
    #           WAIT: `(q1 & m5)` = `(m2^q3) & m5`; `(m4 & (q1 ^ (m2&m5) ^ (q2&m6)))`:
    #           Notice `m4 & q1` + `m4 & m2 & m5` + `m4 & q2 & m6`!
    #           Write `u_m3 = (q1 & (m5 ^ m4)) ^ (m4 & ((m2 & m5) ^ (q2 & m6)))`?!
    #           Check: `m4=0 -> q1&m5`; `m4=1 -> q1&~m5 ^ m2&m5 ^ q2&m6 = q1 ^ q3&m5 ^ q2&m6`! EXACT!!
    #           NOW COUNT WIRES TO COMPUTE AND ERASE `w_rp1 = m3 & u_m3` WITH **ZERO `cond=m`!!**:
    #             WAIT: `q3` (wire 1), `u_m3` (wire 2), `w_rp1 = (m3 & u_m3) ^ ~s` (wire 3)!!
    #             **ONLY THREE WIRES (`q3, u_m3, w_rp1`) -> TWO FREE WIRES DURING ROW 3!!**
    #             **ZERO `cond=m`!! `0.00 T` ERASE FOR `w_rp1`!! `0.00 T` ERASE FOR `u_m3`!!**
    #             WAIT A SECOND!! HOW MANY ANDs IS `u_m3`?!
    #               `u_m3 = ((m2^q3) & (m4^m5)) ^ (m4 & t_56)` where `t_56 = (m2&m5) ^ ((m1^q3)&m6)` (2 ANDs)!
    #               WAIT: compute `t_56` (wire 2, 2 ANDs) -> `u_m3` (wire 3, 2 ANDs) -> `w_rp1 = m3 & u_m3` (wire 4, 1 AND) ->
    #               Still need `t_56` to erase `u_m3`!
    #               Wait: `t_56 = (m2&m5) ^ ((m1^q3)&m6)` only has 1 `m4` outside (`m4 & t_56`)!
    #               Expand `m4 & t_56 = (m2 & m4 & m5) ^ (q2 & m4 & m6)` -> erase `t_56` BEFORE `NW.fwd` (`0 T`!),
    #               and when erasing `u_m3` AFTER `NW.fwd`, pay `m4 & ((m2&m5) ^ (q2&m6))` via `pay_prod3(m2, m4, m5, m)` (0.50 T)
    #               + `pay_prod3(m1^q3, m4, m6, m)` (0.50 T) — **ONLY `1.00 T` TOTAL, ZERO `cond=m`, `3` WIRES (`q3, u_m3, w_rp1`) -> `2` FREE WIRES!!**
    #   **OH!! MY!! GOD!! CHECK THAT!!**
    #     - Compute `t_56` (`2` T) -> compute `u_m3` (`2` T) -> erase `t_56` (`0` T!) -> compute `w_rp1 = (m3 & u_m3)^~s` (`1` T)!
    #     - Run Row 3 (`q3, u_m3, w_rp1` = **3 wires -> 2 FREE!!**)
    #     - Erase `w_rp1` (`0.00 T`!!), erase `u_m3` (`1.00 T` via 2 `pay_prod3`s!!)!
    #     - Forward = `6.00 T`, Reverse = `6.00 T` -> **ONLY `12.00 T` TOTAL FOR `R_P[1]` (ZERO `cond=m`!!)**!!
    #   WAIT: what about `cin` of Row 3 (`row_Bhi`)?
    #     Remember we ONLY have **6** remaining col-0 bits (`B0, B1, B2, t_h, A_P[0]^~s, R_P[0]^~s`) (7 for nh=6: + `t_1`)
    #     and we have **5** late rows (`row(5), 4, 3, 2, 1`)!
    #     SO for `nh=5`, we need Row 3 (`row_Bhi`) to take **1** col-0 bit (`B0`) ->
    #     WAIT: if Row 3 has `q3, u_m3, w_rp1` (3 wires), can we put `B0` in Row 3? No, 4 wires!
    #     **SO PUT `B0` IN `row(6)` (`cin = B0`) BY MOVING `q33` TO ROW 3 (`row_Bhi`), NO: `row_Bhi` has `q3` at col 3!**
    #     **EASY!! PUT `A_P[0]^~s` AT `row_AP[0]`? No, `row_AP` is `y[1:]`!**
    #     **EVEN EASIER: ERASE `u_m3` BEFORE ROW 3? Wait: `w_rp1` ONLY depends on `m3 & u_m3`!**
    #     If we erase `u_m3` BEFORE Row 3 (leaving ONLY `q3, w_rp1` = 2 wires -> **1 SPARE WIRE FOR `B0`!!**),
    #     then to erase `w_rp1` we use `cond = m_rp1` (prob 1/2 -> `0.5 * 4 = 2.00 T`!) ->
    #     actually `6 + 2 = 8 T` vs `6` -> ONLY `+2.00 T` each way (`+4 T`) AND gives `row_Bhi` `B0` (`cin`) AND `C_entry = 2`!
    #     CHECK `nh=6` (`t_2, t_1` = 2 h-carries -> 7 col-0 bits for 6 rows -> needs Row 3 to take `B0` AND `B1`!):
    #       On `nh=5`: ONLY 6 col-0 bits (`B0, B1, B2, t_h, A_P[0]^~s, R_P[0]^~s`) -> 1 in Row 3 + 5 in late rows (`5,4,3,2,1`) = **EXACT 6 = 6 FIT!!**
    # =========================================================================
    def _build_rp1_with_q3(q3_w, w_tgt=None):
        _mq3 = wbit(q3_w)
        _t56 = compute_prod(c, mm[2], mm[5])
        xor_prod(c, mm[1] ^ _mq3, mm[6], _t56)
        _um3 = compute_prod(c, mm[2] ^ _mq3, mm[4] ^ mm[5])
        xor_prod(c, mm[4], wbit(_t56), _um3)
        # Erase _t56 (0 T!):
        mt = c.hmr(_t56); c.free_([_t56])
        pay_prod(c, mm[2], mm[5], mt)
        pay_prod(c, mm[1] ^ _mq3, mm[6], mt)
        # Compute w_rp1 = (m3 & _um3) ^ ~s:
        if w_tgt is None:
            w = compute_prod(c, mm[3], wbit(_um3))
        else:
            w = w_tgt
            _ac_mask(c, mm[3], wbit(_um3), w)
        apply_lin(c, w, mns)
        # Erase _um3 via 2 pay_prod3s (1.00 T!):
        mu = c.hmr(_um3); c.free_([_um3])
        pay_prod(c, mm[2] ^ _mq3, mm[4] ^ mm[5], mu)
        pay_prod3(c, mm[2], mm[4], mm[5], mu)
        pay_prod3(c, mm[1] ^ _mq3, mm[4], mm[6], mu)
        return w

    def _erase_rp1_with_q3(q3_w, w):
        _mq3 = wbit(q3_w)
        mw = c.hmr(w); c.free_([w])
        pay_lin(c, mns, mw)
        rt56 = compute_prod(c, mm[2], mm[5], cond=mw)
        c.push_cond(mw); xor_prod(c, mm[1] ^ _mq3, mm[6], rt56); c.pop_cond()
        rum3 = compute_prod(c, mm[2] ^ _mq3, mm[4] ^ mm[5], cond=mw)
        c.push_cond(mw)
        xor_prod(c, mm[4], wbit(rt56), rum3)
        pay_prod(c, mm[3], wbit(rum3), mw)
        c.pop_cond()
        mu = c.hmr(rum3); c.free_([rum3])
        c.push_cond(mw)
        pay_prod(c, mm[2] ^ _mq3, mm[4] ^ mm[5], mu)
        pay_prod(c, mm[4], wbit(rt56), mu)
        c.pop_cond()
        mt = c.hmr(rt56); c.free_([rt56])
        c.push_cond(mw)
        pay_prod(c, mm[2], mm[5], mt)
        pay_prod(c, mm[1] ^ _mq3, mm[6], mt)
        c.pop_cond()

    j_crp1 = len(c.ops)
    w_rp1 = _build_rp1_with_q3(q3)
    bank_crp1 = c.free[:]
    def undo_crp1():
        _erase_rp1_with_q3(q3, w_rp1)
        c.reclaim([w_rp1])
    c.install(j_crp1, undo_crp1, bank_crp1)

    w_B0 = compute_maj(c, B_list[0], B_list[1], B_list[2])
    # Live: q3, w_rp1, w_B0 = 3 wires -> 2 FREE!
    apply_lin(c, q3, mns)  # q3 holds q3 ^ ~s!
    c.x(z[2])              # z[2] holds ~z[2] = m1 ^ ~s!
    _add_row_early(c, [w_B0, w_rp1, z[2], q3], y, None, mhi, mlo_a, mlo_b, is_last_c0_only=True)
    c.x(z[2])
    apply_lin(c, q3, mns)
    erase_maj(c, B_list[0], B_list[1], B_list[2], w_B0)

    j_erp1 = len(c.ops)
    bank_erp1 = c.free[:]
    _erase_rp1_with_q3(q3, w_rp1)
    def undo_erp1():
        _build_rp1_with_q3(q3, w_tgt=w_rp1)
    c.install(j_erp1, undo_erp1, bank_erp1)
    # KEEP `q3` ALIVE FOR LATE ROW 4 (`A_P[0]^~s`)!!

    # Allocate c1 NOW! (y is 8-bit, q3 live -> 3 FREE WIRES!)
    c1 = c.alloc()[0]
    y.append(c1)

    # =========================================================================
    # LATE ROW 4: `row(5)` (8-bit! src[5] = ~s, src[6] = s via splice on z[1] -> ZERO k_s!!)
    #   cin = A_P[0]^~s = ((m2&m3) ^ (m1&m5) ^ (q3&(m3^m5^m6))) ^ ~s!
    #   Live: q3, w_A0 = 2 wires -> 2 FREE! ZERO `q3` RECOMPUTE!!
    # =========================================================================
    w_A0 = quad_compute(c, [(mm[2], mm[3]), (mm[1], mm[5]), (mq3, mm[3] ^ mm[5] ^ mm[6])], lin_mask=mns)
    src5, t5 = row_src(5, len(y))
    # Put ~s at col 5 (-1) and s at col 6 (-2) via splice on z[1]!
    src5[5] = -1; src5[6] = -2
    j5 = len(c.ops); blk5 = len(c.blocks)
    _add_row_full(c, src5, y, w_A0, mhi, mlo_a, is_last_c1=False)
    c.ops[j5 + 1 : -1] = splice(c, c.ops[j5 + 1 : -1], {-1, -2}, z[1],
                                lambda q_id, t: c.x(t) if q_id == -1 else None)
    c.blocks[blk5] = splice(c, c.blocks[blk5], {-1, -2}, z[1],
                            lambda q_id, t: c.x(t) if q_id == -1 else None)
    untouch(5, t5)
    quad_erase(c, w_A0, [(mm[2], mm[3]), (mm[1], mm[5]), (mq3, mm[3] ^ mm[5] ^ mm[6])], lin_mask=mns)
    # KEEP `q3` ALIVE FOR LATE ROW 5 (`R_P[0]^~s`)!!

    # =========================================================================
    # LATE ROW 5: `row(4)` (8-bit! cin = R_P[0]^~s = (m2^q3) ^ (m2 & p3x) ^ ((m1^q3) & (p34^m6)) ^ ~s)
    #   Compute w_rp0 using ALREADY-LIVE `q3`, then erase `p34, p3x` BEFORE row(4) ->
    #   WAIT: `p3x = m3 & (m4^m5)`, `p34 = m3 & m4` ->
    #   Notice `(m2 & p3x) ^ ((m1^q3) & p34) ^ ((m1^q3) & m6)`
    #     = `(m2 & m3 & (m4^m5)) ^ ((m1^q3) & m3 & m4) ^ ((m1^q3) & m6)`!!
    #   EVEN BETTER: erase `p34, p3x` BEFORE row(4) -> live = `q3, w_rp0` = 2 wires -> 2 FREE!
    #   And erase `w_rp0` via 2 `pay_prod3`s (`0.50 T` each = `1.00 T` TOTAL, ZERO `cond=m`!!)!!
    #   CHECK THAT!!
    #     RP0 = (m2^q3) ^ ((m1^q3)&m6) ^ (m2 & m3 & (m4^m5)) ^ ((m1^q3) & m3 & m4)!!
    #     Every cubic term has degree 3 in live `(T, q3)`, so `pay_prod3` erases ALL OF IT for ONLY `1.00 T` (ZERO `cond=m`!!)!
    # =========================================================================
    def compute_rp0_with_q3(q3_w):
        _mq3 = wbit(q3_w)
        j = len(c.ops)
        _p34 = compute_prod(c, mm[3], mm[4])
        _p3x = compute_prod(c, mm[3], mm[4] ^ mm[5])
        w = compute_prod(c, mm[2], wbit(_p3x))
        xor_prod(c, mm[1] ^ _mq3, wbit(_p34) ^ mm[6], w)
        apply_lin(c, w, mm[2] ^ _mq3 ^ mns)
        erase_prod(c, mm[3], mm[4] ^ mm[5], _p3x)
        erase_prod(c, mm[3], mm[4], _p34)
        bank = c.free[:]
        def undo():
            mw = c.hmr(w); c.free_([w])
            pay_lin(c, mm[2] ^ _mq3 ^ mns, mw)
            pay_prod(c, mm[1] ^ _mq3, mm[6], mw)
            pay_prod3(c, mm[2], mm[3], mm[4] ^ mm[5], mw)
            pay_prod3(c, mm[1] ^ _mq3, mm[3], mm[4], mw)
            c.reclaim([w])
        c.install(j, undo, bank)
        return w

    def erase_rp0_with_q3(q3_w, w):
        _mq3 = wbit(q3_w)
        j = len(c.ops)
        bank = c.free[:]
        mw = c.hmr(w); c.free_([w])
        pay_lin(c, mm[2] ^ _mq3 ^ mns, mw)
        pay_prod(c, mm[1] ^ _mq3, mm[6], mw)
        pay_prod3(c, mm[2], mm[3], mm[4] ^ mm[5], mw)
        pay_prod3(c, mm[1] ^ _mq3, mm[3], mm[4], mw)
        def undo():
            _p34 = compute_prod(c, mm[3], mm[4])
            _p3x = compute_prod(c, mm[3], mm[4] ^ mm[5])
            _ac_mask(c, mm[2], wbit(_p3x), w)
            xor_prod(c, mm[1] ^ _mq3, wbit(_p34) ^ mm[6], w)
            apply_lin(c, w, mm[2] ^ _mq3 ^ mns)
            erase_prod(c, mm[3], mm[4] ^ mm[5], _p3x)
            erase_prod(c, mm[3], mm[4], _p34)
        c.install(j, undo, bank)

    w_rp0 = compute_rp0_with_q3(q3)
    src4, t4 = row_src(4, len(y))
    _add_row_full(c, src4, y, w_rp0, mhi, mlo_a, is_last_c1=False)
    untouch(4, t4)
    erase_rp0_with_q3(q3, w_rp0)
    erase_prod(c, mm[1], mm[2], q3)  # DONE WITH `q3` FOREVER!! (Computed ONCE across the ENTIRE circuit!!)

    # =========================================================================
    # LATE ROWS 6, 7, 8 (`row(3), row(2), row(1)`): B1, B2, t_h! (ALL 3 FREE WIRES -> 6.00 T rev!!)
    # =========================================================================
    w_B1 = compute_maj(c, B_list[3], B_list[4], B_list[5])
    src3, t3 = row_src(3, len(y))
    _add_row_full(c, src3, y, w_B1, mhi, mlo_a, is_last_c1=False)
    untouch(3, t3)
    erase_maj(c, B_list[3], B_list[4], B_list[5], w_B1)

    w_B2 = compute_maj(c, first, second, B_list[6])
    src2, t2 = row_src(2, len(y))
    _add_row_full(c, src2, y, w_B2, mhi, mlo_a, is_last_c1=False)
    untouch(2, t2)
    erase_maj(c, first, second, B_list[6], w_B2)

    assert nh == 5  # clean nh=5 first!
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
            _ac_mask(c, wbit(_a) ^ odd, wbit(_b) ^ odd, w_th)
            apply_lin(c, w_th, odd)
            erase_maj(c, h012, h_list[3], h_list[4], _b)
            erase_maj(c, h_list[0], h_list[1], h_list[2], _a)
        c.install(j, undo, bank)

    w_th = compute_th_only()
    src1, t1_w = row_src(1, len(y))
    _add_row_full(c, src1, y, w_th, mhi, mlo_a, is_last_c1=True)
    untouch(1, t1_w)
    erase_th_only(w_th)

    # Final Clifford fixup:
    c.flip(L_w)
    c.cx(c0, c1)
    k_add = ((M_const + ca) >> 6) & 3
    if k_add == 1:
        c.cx(c0, c1); c.x(c0)
    elif k_add == 2:
        c.x(c1)
    elif k_add == 3:
        c.x(c0); c.cx(c0, c1)
    return c, y


def test_4qP():
    H_ref = make_h_4qP(6, 5, -1)
    c, y = build_L6_h5_4qP2(nh=5, ub=-1)
    rev = c.rev(c.ops)
    fwd_t = c.toffolis_exp(c.ops)
    rev_t = c.toffolis_exp(rev)
    tot_t = fwd_t + rev_t
    print(f"Built L6_h5_4qP2_ubm1: peak={c.peak}, free={len(c.free)}, fwd={fwd_t:.3f} rev={rev_t:.3f} TOT={tot_t:.3f} T", flush=True)
    row_tot = 0.0
    for idx_r, r in enumerate(c.rows):
        row_tot += r[6] + r[7]
        print(f"  row {idx_r}: fwd={r[6]:5.2f} rev={r[7]:5.2f} tot={r[6]+r[7]:5.2f} (C_fwd={r[4]}, C_rev={r[5]})", flush=True)
    print(f"  Rows subtotal = {row_tot:.3f} T, Cubic+compress subtotal = {tot_t - row_tot:.3f} T", flush=True)

    p = np.r_[np.arange(-(1 << 19), -(1 << 19) + 16384),
              np.arange(-16384, 16384),
              np.arange((1 << 19) - 16384, 1 << 19)].astype(np.int64)
    s = core.K.Sim(len(p), 35, seed=2028)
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
    tmp_kmx = HERE / "_tmp_L6h5_4qP2.kmx"
    tmp_kmx.write_bytes(core.K.kmx_text(c, list(range(29))).encode())
    aud = audit_kmx(tmp_kmx)
    print(f"  AUDIT MATCH: {aud}", flush=True)
    assert abs(aud["expected"] - tot_t) < 1e-9
    tmp_kmx.unlink()


if __name__ == "__main__":
    test_4qP()
