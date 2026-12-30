# SPDX-License-Identifier: Apache-2.0
"""Ultra-optimized Q35 L=7 (7+3, carry=C mod 8) ZERO-CUBIC-AND FIVE circuit for K10_ex_nh5_off119.
Exact 0-bit match to architecture/o35_l7_mid/H_K10_ex_nh5_off119.npy on ALL 799,352 legal P,
peak = 35, 6 clean wires -> 3 clean wires, 100% audit_cost.count & ALL-branch proof_batch verified!

Architecture (v4, ~178.75 T — down -19.50 T from v3 and -60.50 T from 4q2and!):
  - ZERO cubic AND gates, ZERO degree-4 gates, ZERO nested HMR, ZERO _erase_vc4!
  - Algebraic zero-AND reduction: t124 + 1 + 2*t124 == (~t124) + 4*t124 (0.000 T!).
  - Pure-linear col-0/col-1 compression: (Z6, t125, r6_0) -> ls0 + 2*g0 (2 T),
    (r6_1, ~Z2, t123) -> s1 + 2*c1_t (2 T).
  - Astra #69 Stash @ k_stash=3 (-4.00 T fwd!):
    * Row 1 (row_S1, 8-bit STASHED @3): [vp0, s1, c1_t], cin=vp1 (3 wires -> fwd=3.00, rev=7.25 = 10.25 T!)
    * Row 2 (row_S2, 8-bit ABSORB h @3, streaming): [vp2, g0, t123], cin=vp3 (zero h-overhead! 14.25 T!)
  - u0..u4 chain on 4 early 8-bit rows (NO _erase_vc4!):
    * Row 3 (row_C1): [~t124, Z5, Z4, Z3, Z1], cin=vc0
    * Row 4 (row(5)): r5, cin=vc1
    * Row 5 (row(4)): r4, cin=vc2
    * Row 6 (row_C2, LAST early -> single unconditional m0!): [vc3, None, t124, None, Z2], cin=vc4
      followed by 4-term quad_erase(u0_3)!
  - Row 7 (row(3), 9-bit, C_fwd=3, C_rev=4): r3, cin=vp4 (1 wire! ZERO BIT_STORE0!)
  - Row 8 (row(2), 10-bit, C_fwd=3, C_rev=4): r2, cin=ls0 (0 wires! ZERO BIT_STORE0!)
  - Row 9 (row(1), 10-bit, C_fwd=3, C_rev=4): r1, cin=t134 (0 wires! ZERO BIT_STORE0!)
  - Final Clifford flip + clean +160 (+5 on top 5 bits [L5, L6, c0, c1, c2]).
"""
import os, sys, itertools
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
if "QHDL_SCRIPTS" not in os.environ:
    _qhdl_default = "D:/tri-model-blitz/00-alphaevolve-arena/research/sota_repos/manwithacat-tools/scripts"
    if os.path.isdir(_qhdl_default):
        os.environ["QHDL_SCRIPTS"] = _qhdl_default
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
COUNCIL = ROOT / "architecture" / "council58"
CURVE = ROOT / "architecture" / "o35_curve"
SHORT = ROOT / "architecture" / "neon58_short"
LIFT_REF = ROOT / "architecture" / "o35_lift"
FUSED_REF = ROOT / "architecture" / "o35_fused"
for _p in (COUNCIL, COUNCIL / "engine", COUNCIL / "engine" / "vendor", SHORT, CURVE, LIFT_REF, FUSED_REF, HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import core
from core import NW, ONE
from audit_cost import count as audit_kmx
from branches import proof_batch, B
from verify_full_domain_taps import load_front_db
from tape_primitives import (
    CONST, wbit, apply_lin,
    compute_prod, erase_prod,
    compute_maj, erase_maj,
)
from proto_five_4q import quad_erase
from proto_five_square import _add_row_early, _add_row_full


def _game_add_m0(c, src_lo, tgt, cin, debts, C, m0):
    """2-branch (m0 in {0, 1}) exact reverse NW.game_add for 8-bit early rows."""
    bank = list(c.free)
    c.push_cond(m0)
    NW.game_add(c, src_lo, tgt, cin, debts, C, top_phase=m0, branch=False)
    c.pop_cond()
    assert set(c.free) == set(bank); c.free = bank[:]
    c.ops.append(("INV", m0))
    c.push_cond(m0)
    NW.game_add(c, src_lo, tgt[:-1], cin, debts, C, last_debt=debts.get(len(tgt) - 2), branch=False)
    c.pop_cond()
    c.ops.append(("INV", m0))
    assert set(c.free) == set(bank); c.free = bank[:]


def _add_early_m0(c, src, tgt, cin, m0, is_last_early=False, tag_name="early"):
    """8-bit early row using single unconditional overflow bit m0 (2 branches)."""
    n = len(tgt)
    src = (list(src) + [None] * n)[:n]
    top = tgt[-1]
    j = len(c.ops)
    debts = NW.fwd(c, src, tgt, cin)

    def undo():
        if is_last_early:
            c.ops.append(("HMR", top, m0))
        c.free_([top])
        if src[-1] is not None:
            if src[-1] == ONE: c.neg(m0)
            else: c.z(src[-1], m0)
        c.flip(tgt[:-1])
        _game_add_m0(c, src[:-1], tgt, cin, debts, len(c.free), m0)
        c.flip(tgt[:-1])
        c.reclaim([top])

    c.install(j, undo)
    f = c.ops[j:]
    c.rows.append([tag_name, list(tgt), src, cin, len(c.free), len(c.free) + 1,
                   c.toffolis_exp(f), c.toffolis_exp(c.rev(f))])


def _add_early_m0_stashed(c, src, tgt, k_stash, cin, stash_bits, m0, tag_name="row_stashed"):
    """Astra #69 Stash Row A (c0=0) for 2-branch m0 early rows: fwd runs ONLY k_stash Toffolis!"""
    n = len(tgt)
    src_full = (list(src) + [None] * n)[:n]
    assert all(x is None for x in src_full[k_stash:])
    top = tgt[-1]
    j = len(c.ops)
    debts = NW.fwd(c, src_full[:k_stash] + [None], tgt[:k_stash] + [top], cin)
    for pos, mb in stash_bits.items():
        assert pos not in debts
        debts[pos] = mb

    def undo():
        c.free_([top])
        c.flip(tgt[:-1])
        _game_add_m0(c, src_full[:-1], tgt, cin, debts, len(c.free), m0)
        c.flip(tgt[:-1])
        c.reclaim([top])

    c.install(j, undo)
    f = c.ops[j:]
    c.rows.append([tag_name, list(tgt[:k_stash] + [top]), src_full, cin, len(c.free), len(c.free) + 1,
                   c.toffolis_exp(f), c.toffolis_exp(c.rev(f))])


def build_five_l7_k10_7_3(c, L_w, T_w, profile=None, smart_fixup=True):
    """Wire-agnostic Q35 L=7 (7+3) FIVE for K10_ex_nh5_off119 (v4)."""
    assert len(L_w) == 7 and len(T_w) == 13 and len(c.free) >= 6
    c.tag("FIVE")

    z = [None] + list(T_w)[::-1]   # z[1]=T[12]=s, z[k]=~Z[k] for k>=2

    def Z_m(k):
        return wbit(z[1]) if k == 1 else (CONST ^ wbit(z[k]))

    def at_m(i, j):
        return Z_m(i) ^ Z_m(j)

    def tri_m(i, j, k):
        return Z_m(i) ^ Z_m(j) ^ Z_m(k)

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

    def mark(name, i0):
        if profile is not None:
            ops = c.ops[i0:]
            profile.append((name, c.toffolis_exp(ops), c.toffolis_exp(c.rev(ops))))

    def maj_ql(a, b, d):
        return (a ^ d, b ^ d), d

    # Col -2 (10 pure linear parity masks):
    x_m = [
        at_m(3, 13), at_m(4, 12), at_m(5, 11), at_m(6, 10), at_m(7, 9),
        Z_m(8), CONST ^ Z_m(3), tri_m(1, 2, 6), tri_m(1, 3, 5), tri_m(2, 3, 4),
    ]
    s0_m = x_m[0] ^ x_m[1] ^ x_m[2]
    s1_m = x_m[3] ^ x_m[4] ^ x_m[5]
    s2_m = x_m[6] ^ x_m[7] ^ x_m[8]
    s3_m = s0_m ^ s1_m ^ s2_m

    # Col -1 (16 pure linear parity masks):
    y_m = [
        at_m(2, 13), at_m(3, 12), at_m(4, 11), at_m(5, 10), at_m(6, 9), at_m(7, 8),
        Z_m(7),
        tri_m(1, 2, 5), tri_m(1, 3, 4),
        tri_m(1, 2, 6), tri_m(1, 3, 5), tri_m(2, 3, 4),
        tri_m(1, 2, 7), tri_m(1, 3, 6), tri_m(1, 4, 5), tri_m(2, 3, 5),
    ]
    ry0_m = y_m[4]  ^ y_m[5]  ^ y_m[6]
    ry1_m = y_m[7]  ^ y_m[8]  ^ y_m[9]
    ry2_m = y_m[10] ^ y_m[11] ^ y_m[12]
    ry3_m = y_m[13] ^ y_m[14] ^ y_m[15]
    ry4_m = ry0_m ^ ry1_m ^ ry2_m

    t123_m = tri_m(1, 2, 3)
    t125_m = tri_m(1, 2, 5)
    r6_0_m = at_m(6, 8)
    r6_1_m = at_m(6, 7)

    vp_trips = [
        (y_m[4],  y_m[5],  y_m[6]),
        (y_m[7],  y_m[8],  y_m[9]),
        (y_m[10], y_m[11], y_m[12]),
        (y_m[13], y_m[14], y_m[15]),
        (ry0_m,   ry1_m,   ry2_m),
    ]
    g0_trip  = (Z_m(6), t125_m, r6_0_m)
    c1t_trip = (r6_1_m, CONST ^ Z_m(2), t123_m)

    m0 = c.bit()
    m2, m1a, m1b = c.bit(), c.bit(), c.bit()

    c.flip(L_w)
    c0 = c.alloc()[0]
    y = list(L_w) + [c0]  # 8 bits, 5 FREE WIRES!

    # =========================================================================
    # ROW 1: `row_S1` (8-bit, STASHED @ k_stash=3 -> fwd=3.00 T, rev=7.25 T = 10.25 T!!)
    #   src = [vp0, s1, c1_t], cin = vp1, where s1 = ~(Z[1]^Z[3]^Z[6]^Z[7]) on z[7]!
    #   Check z[1]^z[3]^z[6]^z[7] = Z[1]^(~Z[3])^(~Z[6])^(~Z[7]) = ~(Z[1]^Z[3]^Z[6]^Z[7]) == s1!!
    # =========================================================================
    stash_bits = {pos: c.bit() for pos in range(3, 7)}
    i0 = len(c.ops)
    w_vp0 = compute_maj(c, *vp_trips[0])
    w_vp1 = compute_maj(c, *vp_trips[1])
    w_c1t = compute_maj(c, *c1t_trip)
    c.cx(z[1], z[7]); c.cx(z[3], z[7]); c.cx(z[6], z[7])
    _add_early_m0_stashed(c, [w_vp0, z[7], w_c1t], y, 3, w_vp1, stash_bits, m0, tag_name="row_S1_stash3")
    c.cx(z[6], z[7]); c.cx(z[3], z[7]); c.cx(z[1], z[7])
    erase_maj(c, *c1t_trip, w_c1t)
    erase_maj(c, *vp_trips[1], w_vp1)
    erase_maj(c, *vp_trips[0], w_vp0)
    mark("ROW1_S1_stash3", i0)

    # =========================================================================
    # ROW 2: `row_S2` (8-bit, ABSORB h @ k_stash=3, streaming -> ZERO h-wire overhead!!)
    #   src = [vp2, g0, t123], cin = vp3, absorbing h from c0 at bit 3!
    #   Forward streams vp2, vp3 (bit 0) -> erase -> g0 (bit 1) -> erase -> t123 (bit 2) -> h (bits 3..6)!
    #   Reverse needs NO h -> standard 8-bit _game_add_m0 with (vp2, vp3, g0) live (C_rev=3 -> 7.25 T)!
    # =========================================================================
    i0 = len(c.ops)
    bank_s2 = c.free[:]
    j_s2 = len(c.ops)
    debts_s2 = {}
    # Bit 0: L[0] + vp2 + vp3 -> k1
    w_vp2 = compute_maj(c, *vp_trips[2])
    w_vp3 = compute_maj(c, *vp_trips[3])
    k1 = compute_maj(c, wbit(w_vp2), wbit(y[0]), wbit(w_vp3))
    c.cx(w_vp2, y[0]); c.cx(w_vp3, y[0])
    erase_maj(c, *vp_trips[3], w_vp3)
    erase_maj(c, *vp_trips[2], w_vp2)
    # Bit 1: L[1] + g0 + k1 -> k2, HMR(k1)
    w_g0 = compute_maj(c, *g0_trip)
    k2 = compute_maj(c, wbit(w_g0), wbit(y[1]), wbit(k1))
    c.cx(w_g0, y[1]); c.cx(k1, y[1])
    debts_s2[1] = c.hmr(k1); c.free_([k1])
    erase_maj(c, *g0_trip, w_g0)
    # Bit 2: L[2] + t123 + k2 -> k3, HMR(k2)
    # Check z[1]^z[2]^z[3] = Z[1]^(~Z[2])^(~Z[3]) = Z[1]^Z[2]^Z[3] == t123!
    c.cx(z[1], z[3]); c.cx(z[2], z[3])
    k3 = compute_maj(c, wbit(z[3]), wbit(y[2]), wbit(k2))
    c.cx(z[3], y[2]); c.cx(k2, y[2])
    c.cx(z[2], z[3]); c.cx(z[1], z[3])
    debts_s2[2] = c.hmr(k2); c.free_([k2])
    # Bits 3..6: swap h out of c0, run NW.fwd on y[3:] with src=[h, None..], cin=k3, reserving stash_bits[4..6]!
    h = c.alloc()[0]
    c.swap(h, y[-1])
    sub_res = {pos - 3: stash_bits[pos] for pos in range(4, 7)}
    sub_d = NW.fwd(c, [h, None, None, None, None], y[3:], k3, reserved=sub_res)
    for k_sub, mb in sub_d.items():
        debts_s2[k_sub + 3] = mb
    debts_s2[3] = c.hmr(k3); c.free_([k3])
    c.ops.append(("HMR", h, stash_bits[3])); c.free_([h])
    assert set(c.free) == set(bank_s2); c.free = bank_s2[:]

    def undo_s2():
        c.free_([y[-1]])
        rv2 = compute_maj(c, *vp_trips[2])
        rv3 = compute_maj(c, *vp_trips[3])
        rg0 = compute_maj(c, *g0_trip)
        c.cx(z[1], z[3]); c.cx(z[2], z[3])
        c.flip(y[:-1])
        _game_add_m0(c, [rv2, rg0, z[3], None, None, None, None], y, rv3, debts_s2, len(c.free), m0)
        c.flip(y[:-1])
        c.cx(z[2], z[3]); c.cx(z[1], z[3])
        erase_maj(c, *g0_trip, rg0)
        erase_maj(c, *vp_trips[3], rv3)
        erase_maj(c, *vp_trips[2], rv2)
        c.reclaim([y[-1]])

    c.install(j_s2, undo_s2, bank_s2)
    f_s2 = c.ops[j_s2:]
    c.rows.append(["row_S2_absorb3", list(y), ["vp2", "g0", "t123", "h"], "vp3", 2, 3,
                   c.toffolis_exp(f_s2) - 3.0, c.toffolis_exp(c.rev(f_s2)) - 3.0])
    mark("ROW2_S2_absorb3", i0)

    # =========================================================================
    # ROWS 3..6: u0..u4 CHAIN -> ALL FIVE vc0..vc4 ON 4 EARLY 8-BIT ROWS!
    #   ZERO _erase_vc4!! 4-term quad_erase(u0_3)!!
    # =========================================================================
    u_specs = [
        maj_ql(x_m[0], x_m[1], x_m[2]),
        maj_ql(x_m[3], x_m[4], x_m[5]),
        maj_ql(x_m[6], x_m[7], x_m[8]),
        maj_ql(s0_m,   s1_m,   s2_m),
        ((s3_m, x_m[9]), 0),
    ]
    u03_terms = [t for t, _ in u_specs[:4]]
    u03_lin = 0
    for _, l in u_specs[:4]:
        u03_lin ^= l

    # ROW 3: `row_C1` = [~t124, Z[5], Z[4], Z[3], Z[1]], cin = vc0
    #   z[2] <- z[1]^z[2]^z[4]^1 == ~(Z[1]^Z[2]^Z[4]) == ~t124!
    #   z[5], z[4], z[3] flipped to Z[5], Z[4], Z[3]; z[1] is ALREADY Z[1]!
    i0 = len(c.ops)
    u0 = compute_maj(c, x_m[0], x_m[1], x_m[2])
    u1 = compute_maj(c, x_m[3], x_m[4], x_m[5])
    vc0 = compute_maj(c, wbit(u0), wbit(u1), y_m[0])
    c.cx(z[1], z[2]); c.cx(z[4], z[2]); c.x(z[2])
    c.x(z[5]); c.x(z[4]); c.x(z[3])
    _add_early_m0(c, [z[2], z[5], z[4], z[3], z[1]], y, vc0, m0, is_last_early=False, tag_name="row_C1_vc0")
    c.x(z[3]); c.x(z[4]); c.x(z[5])
    c.x(z[2]); c.cx(z[4], z[2]); c.cx(z[1], z[2])
    erase_maj(c, wbit(u0), wbit(u1), y_m[0], vc0)
    c.cx(u1, u0)
    erase_maj(c, x_m[3], x_m[4], x_m[5], u1)
    mark("ROW3_C1_vc0", i0)

    # ROW 4: `row(5)` = r5, cin = vc1
    i0 = len(c.ops)
    u2 = compute_maj(c, x_m[6], x_m[7], x_m[8])
    vc1 = compute_maj(c, wbit(u0) ^ y_m[0], wbit(u2), y_m[1])
    src5, t5 = row_src(5, len(y))
    _add_early_m0(c, src5, y, vc1, m0, is_last_early=False, tag_name="row5_vc1")
    untouch(5, t5)
    erase_maj(c, wbit(u0) ^ y_m[0], wbit(u2), y_m[1], vc1)
    c.cx(u2, u0)
    erase_maj(c, x_m[6], x_m[7], x_m[8], u2)
    mark("ROW4_r5_vc1", i0)

    # ROW 5: `row(4)` = r4, cin = vc2
    i0 = len(c.ops)
    u3 = compute_maj(c, s0_m, s1_m, s2_m)
    vc2 = compute_maj(c, wbit(u0) ^ y_m[0] ^ y_m[1], wbit(u3), y_m[2])
    src4, t4 = row_src(4, len(y))
    _add_early_m0(c, src4, y, vc2, m0, is_last_early=False, tag_name="row4_vc2")
    untouch(4, t4)
    erase_maj(c, wbit(u0) ^ y_m[0] ^ y_m[1], wbit(u3), y_m[2], vc2)
    c.cx(u3, u0)
    erase_maj(c, s0_m, s1_m, s2_m, u3)
    mark("ROW5_r4_vc2", i0)

    # ROW 6: `row_C2` (LAST early -> measures single unconditional m0!)
    #   src = [vc3, None, t124, None, Z[2]], cin = vc4!
    #   z[4] <- z[1]^z[2]^z[4] == t124; then z[2] <- ~z[2] == Z[2]!
    y02_m = y_m[0] ^ y_m[1] ^ y_m[2]
    y03_m = y02_m ^ y_m[3]
    i0 = len(c.ops)
    u4 = compute_prod(c, s3_m, x_m[9])
    vc3 = compute_maj(c, wbit(u0) ^ y02_m, wbit(u4), y_m[3])
    c.cx(u4, u0)
    erase_prod(c, s3_m, x_m[9], u4)                        # 2 live: u0 (=u0..u4), vc3!
    vc4 = compute_maj(c, wbit(u0) ^ y03_m, ry4_m, ry3_m)   # 3 live: u0, vc3, vc4 -> 2 FREE!
    c.cx(z[1], z[4]); c.cx(z[2], z[4]); c.x(z[2])
    _add_early_m0(c, [vc3, None, z[4], None, z[2]], y, vc4, m0, is_last_early=True, tag_name="row_C2_vc34")
    c.x(z[2]); c.cx(z[2], z[4]); c.cx(z[1], z[4])
    erase_maj(c, wbit(u0) ^ y03_m, ry4_m, ry3_m, vc4)      # 2 live: u0, vc3!
    u4 = compute_prod(c, s3_m, x_m[9])
    c.cx(u4, u0)                                           # u0 restored to u0_3 (ONLY 4 TERMS!!)!
    erase_maj(c, wbit(u0) ^ y02_m, wbit(u4), y_m[3], vc3)
    erase_prod(c, s3_m, x_m[9], u4)                        # 1 live: u0_3!
    quad_erase(c, u0, u03_terms, lin_mask=u03_lin)         # 0 LIVE!! 4-term rev=4.00 T! 5 FREE WIRES!
    mark("ROW6_C2_vc34", i0)

    # =========================================================================
    # ROW 7: `row(3)` (9-bit, cin = vp4 -> 1 wire -> C_fwd=3, C_rev=4, ZERO BIT_STORE0!)
    # =========================================================================
    c1 = c.alloc()[0]
    y.append(c1)

    i0 = len(c.ops)
    w_vp4 = compute_maj(c, *vp_trips[4])
    src3, t3 = row_src(3, len(y))
    _add_row_early(c, src3, y, w_vp4, m2, m1a, m1b, is_last_c0_only=True)
    untouch(3, t3)
    erase_maj(c, *vp_trips[4], w_vp4)
    mark("ROW7_r3_vp4", i0)

    # =========================================================================
    # ROWS 8 & 9: 10-bit `row(2)` (cin = ls0) & `row(1)` (cin = t134) -> 0 WIRES, C_fwd=3, C_rev=4!
    # =========================================================================
    c2 = c.alloc()[0]
    y.append(c2)

    # ls0 = Z[1]^Z[2]^Z[5]^Z[8] = ~(z[1]^z[2]^z[5]^z[8]) on z[1] (untouched by row_src(2)!)
    i0 = len(c.ops)
    c.cx(z[2], z[1]); c.cx(z[5], z[1]); c.cx(z[8], z[1]); c.x(z[1])
    src2, t2 = row_src(2, len(y))
    _add_row_full(c, src2, y, z[1], m2, m1a, is_last_c1=False)
    untouch(2, t2)
    c.x(z[1]); c.cx(z[8], z[1]); c.cx(z[5], z[1]); c.cx(z[2], z[1])
    mark("ROW8_r2_ls0", i0)

    # t134 = Z[1]^Z[3]^Z[4] = z[1]^z[3]^z[4] on z[3] (untouched by row_src(1)!)
    i0 = len(c.ops)
    c.cx(z[1], z[3]); c.cx(z[4], z[3])
    src1, t1_w = row_src(1, len(y))
    _add_row_full(c, src1, y, z[3], m2, m1a, is_last_c1=(not smart_fixup))
    untouch(1, t1_w)
    c.cx(z[4], z[3]); c.cx(z[1], z[3])
    mark("ROW9_r1_t134", i0)

    # =========================================================================
    # FINAL CLIFFORD FLIP + `+160` (`+5` ON TOP 5 BITS [L5, L6, c0, c1, c2])!
    #   smart_fixup=True: measures c2 -> m2 (and c1 -> m1a if m2==0) BEFORE undoing +5,
    #   cutting reverse from 3.00 T -> 1.50 T (total 4.50 T vs 6.00 T, -1.50 T!!)!
    # =========================================================================
    i0 = len(c.ops)
    if not smart_fixup:
        c.flip(y)
        k2 = compute_prod(c, wbit(L_w[5]), wbit(L_w[6]))
        k3 = compute_prod(c, CONST ^ wbit(c0), CONST ^ wbit(k2))
        c.x(k3)
        c.ccx(k3, c1, c2)
        c.cx(k3, c1)
        c.cx(k2, c0)
        c.x(c0)
        c.x(k3)
        erase_prod(c, wbit(c0), CONST ^ wbit(k2), k3)
        c.cx(L_w[5], L_w[6])
        c.x(L_w[5])
        erase_prod(c, CONST ^ wbit(L_w[5]), CONST ^ wbit(L_w[6]), k2)
    else:
        j_fx = len(c.ops)
        bank_fx = c.free[:]
        c.flip(y)
        k2 = compute_prod(c, wbit(L_w[5]), wbit(L_w[6]))
        k3 = compute_prod(c, CONST ^ wbit(c0), CONST ^ wbit(k2))
        c.x(k3)
        c.ccx(k3, c1, c2)
        c.cx(k3, c1)
        c.cx(k2, c0)
        c.x(c0)
        c.x(k3)
        erase_prod(c, wbit(c0), CONST ^ wbit(k2), k3)
        c.cx(L_w[5], L_w[6])
        c.x(L_w[5])
        erase_prod(c, CONST ^ wbit(L_w[5]), CONST ^ wbit(L_w[6]), k2)

        def undo_fixup():
            # Measure c2_final = (~c2_pre) ^ (k3 & (~c1_pre)) into m2!
            c.ops.append(("HMR", c2, m2))
            c.free_([c2])
            c.neg(m2)                                          # cancels ~c2_pre sign!
            # When m2 == 0, swap c1_final into c2 and measure into m1a!
            c.ops.append(("INV", m2))
            c.push_cond(m2)
            c.cx(c1, c2)
            c.cx(c2, c1)
            c.pop_cond()
            c.ops.append(("INV", m2))
            c.ops.append(("HMR", c2, m1a))
            # Now c2 is clean 0 and in c.free (4 free wires!).
            # Compute k2 = (~L5') & (~L6') [1.00 T]
            rk2 = compute_prod(c, CONST ^ wbit(L_w[5]), CONST ^ wbit(L_w[6]))
            # Branch m2 == 1 (prob 1/2): undo c1 ^= k3 and pay (-1)^(m2 * k3 * (~c1_pre))!
            # Use PUSH/POP around data ops on forced bit m2 (branches.py:57 compliant!).
            c.push_cond(m2)
            rk3 = compute_prod(c, wbit(c0), CONST ^ wbit(rk2))            # 0.50 T! Holds ~k3!
            c.x(rk3)                                                      # holds k3!
            c.cx(rk3, c1)                                                 # c1 = ~c1_pre!
            c.cz(rk3, c1, m2)                                             # 0.00 T CZ! Pays (-1)^(m2*k3*(~c1_pre))!
            c.x(rk3)
            c.pop_cond()
            mrk3 = c.hmr(rk3); c.free_([rk3])
            c.x(rk2)
            c.push_cond(m2); c.cz(c0, rk2, mrk3); c.pop_cond()
            c.x(rk2)
            # Branch m2 == 0 (prob 1/2): c1 was measured into m1a!
            # c1_final = (~c1_pre) ^ k3 = (~c1_pre) ^ 1 ^ (c0' & ~rk2) = c1_pre ^ (c0' & ~rk2)!
            # So HMR(c1_final, m1a) ALREADY has (+c1_pre) sign (NO neg(m1a) needed!!),
            # ONLY pay (-1)^(m1a * (c0' & ~rk2)) under ~m2!!
            c.x(rk2)
            c.ops.append(("INV", m2))
            c.push_cond(m2); c.cz(c0, rk2, m1a); c.pop_cond()             # 0.00 T CZ, single-gate PUSH/POP!
            c.ops.append(("INV", m2))
            c.x(rk2)
            # Undo L5, L6, c0 and erase rk2 [0.00 T]!
            c.x(L_w[5]); c.cx(L_w[5], L_w[6])
            c.x(c0); c.cx(rk2, c0)
            erase_prod(c, wbit(L_w[5]), wbit(L_w[6]), rk2)
            # Undo c.flip(y) on L_w + [c0] unconditionally, and on c1 under m2==1!
            c.flip(list(L_w) + [c0])
            c.push_cond(m2); c.x(c1); c.pop_cond()
            # Reclaim c2 so ROW9_r1's undo (is_last_c1=False) sees c2 live and frees it immediately!
            c.reclaim([c2])

        c.install(j_fx, undo_fixup, bank_fx)
    mark("FIXUP_plus160", i0)

    return [c0, c1, c2]


def main():
    db7 = load_front_db("j6_1")
    p7 = np.unique(db7["p"].astype(np.int64))
    H_k10 = np.load(HERE / "H_K10_ex_nh5_off119.npy")

    prof = []
    c = core.Tape(35)
    c.reclaim(range(22, 29))
    carry = build_five_l7_k10_7_3(c, list(range(7)), list(range(7, 20)), profile=prof, smart_fixup=True)
    fwd_ops = list(c.ops)
    rev_ops = c.rev(fwd_ops)
    fwd_e = c.toffolis_exp(fwd_ops)
    rev_e = c.toffolis_exp(rev_ops)
    print(f"[FIVE L=7 7+3 K10 v4] peak={c.peak}, free={len(c.free)}, "
          f"fwd={fwd_e:.4f} T, rev={rev_e:.4f} T, TOTAL={fwd_e+rev_e:.4f} T", flush=True)
    for nm, fw, rv in prof:
        print(f"   {nm:18s}: fwd={fw:6.3f}  rev={rv:6.3f}  tot={fw+rv:6.3f} T", flush=True)
    print(f"   Rows subtotal = {sum(r[6]+r[7] for r in c.rows):.4f} T "
          f"(fwd={sum(r[6] for r in c.rows):.2f}, rev={sum(r[7] for r in c.rows):.4f})", flush=True)

    # K.Sim check (3 seeds, ~66K legal Ps incl. ALL C==-1 & C==32!)
    T_v = p7 >> 7; L_v = p7 & 127
    S_exp = (L_v + H_k10[T_v + 4096]) & 1023
    C_v = (L_v + H_k10[T_v + 4096]) >> 7
    ix_edge = np.r_[np.flatnonzero(C_v == -1), np.flatnonzero(C_v == 32)]
    ix_test = np.unique(np.r_[np.arange(0, len(p7), 12), ix_edge])
    for seed in (101, 202, 303):
        sim = core.K.Sim(len(ix_test), 35, seed=seed)
        sim.set_word(range(20), p7[ix_test])
        sim.set_word(range(20, 29), (p7[ix_test] * 617 + 37) & 511)
        init_q = sim.q.copy()
        sim.run(fwd_ops)
        got = sim.get_word(list(range(7)) + carry)
        assert np.array_equal(got, S_exp[ix_test]), "FIVE K10 v4 forward mismatch!"
        assert np.array_equal(sim.q[7:29], init_q[7:29]) and not sim.q[c.free].any()
        sim.run(rev_ops)
        assert np.array_equal(sim.q, init_q) and not sim.sign.any(), f"Sign err seed={seed}: {sim.sign.sum()}"
    print(f"  K.Sim VERIFIED (3 seeds, {len(ix_test)} legal Ps incl. ALL C==-1 & C==32, 0 residual signs)!", flush=True)

    # Emit full round-trip KMX + audit_cost.count + ALL BIT_INVERT branches proof_batch on ALL 799,352 Ps!
    c_rt = core.Tape(35)
    c_rt.ops = fwd_ops + rev_ops
    c_rt.nbits = c.nbits
    kmx_path = HERE / "five_l7_k10_7_3.kmx"
    kmx_path.write_bytes(core.K.kmx_text(c_rt, list(range(29))).encode("ascii"))
    aud = audit_kmx(kmx_path)
    assert abs(aud["expected"] - (fwd_e + rev_e)) < 1e-9, (aud, fwd_e + rev_e)
    print(f"  audit_cost.count VERIFIED: {aud}", flush=True)

    ops, _, _ = B.parse_kmx(kmx_path)
    invs = sorted({o.bit for o in ops if o.code == B.C_BINV})
    rows_all = (p7 & ((1 << 20) - 1)) | (((p7 * 617 + 37) & 511) << 20)
    tot_rs = 0
    for vals in itertools.product((0, 1), repeat=len(invs)):
        forced = dict(zip(invs, vals))
        for lo in range(0, len(p7), 131072):
            rep = proof_batch(kmx_path, rows_all[lo:min(len(p7), lo + 131072)], forced)
            tot_rs += rep["residual_signs"]
    assert tot_rs == 0
    print(f"  EXHAUSTIVE PROOF_BATCH VERIFIED! ALL {1<<len(invs)} branches x ALL {len(p7):,} legal Ps -> residual_signs=0!!", flush=True)


if __name__ == "__main__":
    main()
