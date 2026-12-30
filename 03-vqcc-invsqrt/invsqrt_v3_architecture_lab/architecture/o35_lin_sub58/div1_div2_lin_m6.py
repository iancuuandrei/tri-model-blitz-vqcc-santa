# SPDX-License-Identifier: Apache-2.0
"""Exact Tape(35) audited gate-level builders for Q=35 m=6 DIV1_lin (delta / d) + DIV2_from_D20.

Supports:
  - DIV1_lin (m=6, rows=19, D=20b, sh_ex=0):
      * F1=4, dm1 : telescoping virtual r[-4], ZERO DIV1_LOW! (exact 215.00 T!)
      * F1=4, mux : physical r[-4], bundled j=16..19 + erase(r[-4])
      * F1=5, dm1 : telescoping virtual r[-5], bundled j=16..19 + erase(r[-4])
      * F1=5, mux : physical r[-5], bundled j=16..19 + erase(r[-4], r[-5])
  - DIV2_from_D20 (m=6, rows=19, P=20b, NO sign-copy wire!):
      * mode='dm1'   : telescoping virtual u[-1], ZERO DIV2_LOW! (exact 227.50 T!)
      * mode='mux18' : j=19 dm1, bundled j=16..18 + erase(u[-1])
      * mode='mux19' : full mux j=14..19, bundled j=16..19 + erase(u[-1])
      * mode='f2_0m' : F2=0 full mux j=13..19 (ZERO u[-1] wire, ZERO DIV2_LOW!)
      * mode='f2_0d' : F2=0 dm1 j=13..19 (ZERO u[-1] wire, ZERO DIV2_LOW!)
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
SHORT = ARCH / "neon58_short"
for _p in (COUNCIL, COUNCIL / "engine", COUNCIL / "engine/vendor", SHORT, HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import core
from core import Tape, ONE, NW, K, plus, row
from front import _compute_s_carry, _erase_s_carry


def _emit_j1_undo_first_m6(c, div, s1, win1):
    """Exact DIV1_lin j=1 (9-bit win1, top bit == s1 initially -> constant 1 after framing!).
    7.00 fwd + 6.00 rev = 13.00 T!"""
    for z in win1:
        c.xor(z, ONE, s1)
    pos = len(c.ops)
    debts = NW.fwd(c, div, win1, None)

    def undo_first(win=win1, debts=debts, div=div):
        top = win[-1]
        bit = c.hmr(top)
        c.free_([top])
        low = win[:-1]  # 8 bits
        c.flip(low)
        c.x(low[0])
        cw = {1: ("w", low[0], 1)}
        for i in range(1, 8):
            NW._xor_src(c, div[i], low[i])
            NW._xor_lit(c, cw[i], low[i])
            if i < 7:
                p_w = _compute_s_carry(c, NW, div[i], low[i], cw[i], debts.get(i + 1))
                cw[i + 1] = ("w", p_w, 0)
        t7 = cw[7][1]
        c.x(t7)
        c.cz(t7, low[7], bit)
        c.x(t7)
        for i in (6, 5, 4, 3, 2, 1):
            _erase_s_carry(c, NW, div[i], low[i], cw[i], cw[i + 1][1])
        c.flip(low)
        c.reclaim([top])
        c.x(top)

    c.install(pos, undo_first)
    for z in win1:
        c.xor(z, ONE, s1)


def _compute_dm1_cout(c, sj, s_ref, c_in, a_lo, w_dst=None):
    """Compute c_out = c_in ^ ((1 ^ sj ^ s_ref) & (a_lo ^ c_in)) in 1 AND."""
    c.cx(s_ref, sj)
    c.x(sj)
    if a_lo == ONE:
        c.x(c_in)
        w = c.and_compute(sj, c_in, w_dst)
        c.x(c_in)
    else:
        c.cx(c_in, a_lo)
        w = c.and_compute(sj, a_lo, w_dst)
        c.cx(c_in, a_lo)
    c.x(sj)
    c.cx(s_ref, sj)
    c.cx(c_in, w)
    return w


def _erase_dm1_cout(c, sj, s_ref, c_in, a_lo, w):
    c.cx(c_in, w)
    c.cx(s_ref, sj)
    c.x(sj)
    if a_lo == ONE:
        c.x(c_in)
        c.and_erase(sj, c_in, w)
        c.x(c_in)
    else:
        c.cx(c_in, a_lo)
        c.and_erase(sj, a_lo, w)
        c.cx(c_in, a_lo)
    c.x(sj)
    c.cx(s_ref, sj)


def div1_lin_m6_r19(c, delta, v, F1=4, mode="dm1"):
    """Emit zero-wrap linear DIV1_lin (delta / d) on Q=35, m=6, rows=19 -> 20-bit signed D.
    Live at entry: 16 (delta) + 6 (v) + 4 (k) = 26 -> 9 free wires!
    Live at exit : 20 (D) + 6 (v) + 4 (k) = 30 -> 5 free wires!
    Returns D: 20 wires LSB..MSB ([sig[20], ..., sig[1]] with sig[1] flipped).
    """
    assert len(delta) == 16 and len(v) == 6 and F1 in (4, 5) and mode in ("dm1", "mux")
    c.tag("D1")
    r = dict(enumerate(delta))  # 0..15
    div = [ONE] + list(v) + [ONE]  # 8 bits: div[0]=1, div[1..6]=v[0..5], div[7]=1
    sig = {}

    # Sign copy r[16] = r[15] (s[1]) -> 8 free wires
    r[16] = c.alloc()[0]
    c.cx(r[15], r[16])
    sig[1] = r[16]

    # j = 1 (t = 7): undo_first (13.00 T)
    _emit_j1_undo_first_m6(c, div, sig[1], [r[i] for i in range(7, 16)])

    # j = 2..8 (t = 6..0): exact 9-bit rows, C = 8 -> 0 ghosts (14.00 T each -> 98.00 T)
    for j in range(2, 9):
        t = 8 - j
        s = sig[j] = r[17 - j]
        row(c, s, div, [r[i] for i in range(t, 17 - j)], None)

    # j = 9 (t = -1): r[-1] starts 0 -> 1, carry into bit 0 = 1 ^ s[9] (14.00 T)
    s9 = sig[9] = r[8]
    win9 = [r[i] for i in range(0, 8)]
    for w in win9:
        c.xor(w, ONE, s9)
    c.x(s9)
    plus(c, div[1:], win9, s9)
    c.x(s9)
    for w in win9:
        c.xor(w, ONE, s9)

    # j = 10 (t = -2): r[-2]=0->1, r[-1]=1->s[10]^v[0], carry into bit 0 = v[0] (12.00 T)
    s10 = sig[10] = r[7]
    row(c, s10, div[2:], [r[i] for i in range(0, 7)], v[0])

    # j = 11 (t = -3): allocate r[-1] = s[10]^v[0] (7 free), carry into -1 = v[0] (12.00 T)
    r[-1] = c.alloc()[0]
    c.xor(r[-1], s10, v[0])
    s11 = sig[11] = r[6]
    row(c, s11, div[2:], [r[i] for i in range(-1, 6)], v[0])

    if F1 == 4:
        # j = 12 (t = -4 == p_cut - 1, p = -3, cin = s[12]):
        r[-2] = c.alloc()[0]
        c.xor(r[-2], s11, v[0])
        s12 = sig[12] = r[5]
        row(c, s12, div[2:], [r[i] for i in range(-2, 5)], s12)

        # j = 13 (t = -5 == p_cut - 2, p = -3, cin = v[0]):
        r[-3] = c.alloc()[0]
        c.xor(r[-3], ONE, s12, v[0])
        s13 = sig[13] = r[4]
        row(c, s13, div[2:], [r[i] for i in range(-3, 4)], v[0])

        if mode == "dm1":
            # j = 14..18 (t = -6..-10, virtual r[-4] = s[13] ^ v[j - 14], 5 free wires, ZERO DIV1_LOW!)
            for j in range(14, 19):
                sj = sig[j] = r[17 - j]
                tgt = [r[i] for i in range(-3, 17 - j)]  # len 6, 5, 4, 3, 2
                c_in = div[j - 13]   # v[0]..v[4]
                a_lo = div[j - 12]   # v[1]..v[5]
                src_hi = div[j - 11:] + [None]
                pos_j = len(c.ops)
                w_c = _compute_dm1_cout(c, sj, s13, c_in, a_lo)
                for z in tgt:
                    c.xor(z, ONE, sj)
                dj = NW.fwd(c, src_hi, tgt, w_c)
                for z in tgt:
                    c.xor(z, ONE, sj)
                _erase_dm1_cout(c, sj, s13, c_in, a_lo, w_c)

                def undo_dm1_j(sj=sj, tgt=tgt, c_in=c_in, a_lo=a_lo, src_hi=src_hi, dj=dj):
                    wr = _compute_dm1_cout(c, sj, s13, c_in, a_lo)
                    for z in tgt:
                        c.xor(z, ONE, sj)
                    c.flip(tgt)
                    NW.game_add(c, src_hi, tgt, wr, dj, len(c.free))
                    c.flip(tgt)
                    for z in tgt:
                        c.xor(z, ONE, sj)
                    _erase_dm1_cout(c, sj, s13, c_in, a_lo, wr)

                c.install(pos_j, undo_dm1_j)

            # j = 19 (t = -11, virtual r[-4], 1-bit update on r[-3] -> 1 CCX = 2.00 T!)
            s19 = sig[19] = r[-2]
            c.cx(v[5], r[-3])
            c.cx(s13, s19); c.x(s19); c.x(v[5])
            c.ccx(s19, v[5], r[-3])
            c.x(v[5]); c.x(s19); c.cx(s13, s19)
            sig[20] = r[-3]
        else:
            # F1=4, mux: allocate physical r[-4] = s[13] ^ v[0] (4 free wires)
            # Bundle j = 16..19 (keep j=18, 17, 16 on 3 wires, 1 free for j=19) + erase(r[-4])!
            r[-4] = c.alloc()[0]
            c.xor(r[-4], s13, v[0])
            for j in (14, 15):
                t = 8 - j
                s = sig[j] = r[17 - j]
                win = [r[i] for i in range(-4, 17 - j)]
                a, b = div[-6 - t : -4 - t]
                sub = div[-4 - t :]
                for w in win: c.xor(w, ONE, s)
                c.xor(s, a)
                plus(c, [a] + sub, [b] + win, s)
                c.xor(s, a); c.cx(s, b)
                for w in win: c.xor(w, ONE, s)

            bundle_start = len(c.ops)
            debts_t = {}
            keep_js = [18, 17, 16]
            for j in (16, 17, 18):
                t = 8 - j
                s = sig[j] = r[17 - j]
                win = [r[i] for i in range(-4, 17 - j)]
                a, b = div[-6 - t : -4 - t]
                sub = div[-4 - t :]
                for w in win: c.xor(w, ONE, s)
                c.xor(s, a)
                debts_t[j] = NW.fwd(c, [a] + sub, [b] + win, s)
                c.xor(s, a); c.cx(s, b)
                for w in win: c.xor(w, ONE, s)

            s19 = sig[19] = r[-2]
            x19, y19 = r[-4], r[-3]
            a19, b19 = div[5], div[6]  # v[4], v[5]

            def do_j19():
                i19 = len(c.ops)
                c.cx(a19, b19)
                h19 = c.and_compute(s19, b19)
                c.xor(h19, a19)
                c.xor(x19, ONE, s19)
                undo19 = c.mirror(c.ops[i19:])
                c.xor(y19, x19, h19)
                c.ccx(x19, h19, y19)
                c.ops.extend(undo19)
                c.free_([h19])

            do_j19()
            sig[20] = r[-3]
            b_rm4 = c.hmr(r[-4])
            c.free_([r[-4]])

            def restore_f4_mux():
                c.reclaim([r[-4]])
                c.xor(r[-4], s13, v[0])
                kept = {}
                for j in range(14, 19):
                    pos = j - 12  # 2..6
                    a, b = div[pos - 2], div[pos - 1]
                    sj = sig[j]
                    if j in keep_js:
                        c.xor(b, a); wj = c.and_compute(sj, b); c.xor(b, a); c.xor(wj, a)
                        c.xor(r[-4], wj, div[pos]); kept[j] = wj
                    else:
                        c.xor(r[-4], a, div[pos]); c.xor(b, a); c.ccx(sj, b, r[-4]); c.xor(b, a)
                c.z(r[-4], b_rm4)
                do_j19()
                for j in keep_js:
                    t = 8 - j
                    s = sig[j]
                    win = [r[i] for i in range(-4, 17 - j)]
                    a, b = div[-6 - t : -4 - t]
                    sub = div[-4 - t :]
                    wj = kept[j]; dj = debts_t[j]
                    for w in win: c.xor(w, ONE, s)
                    c.flip(win)
                    if 1 in dj: c.z(wj, dj[1])
                    NW.game_add(c, sub, win, wj, {k - 1: m for k, m in dj.items() if k > 1}, len(c.free))
                    c.flip(win)
                    for w in win: c.xor(w, ONE, s)
                    c.xor(wj, a); c.xor(b, a); c.and_erase(s, b, wj); c.xor(b, a)

            c.install(bundle_start, restore_f4_mux)

    else:
        # F1 == 5:
        r[-2] = c.alloc()[0]
        c.xor(r[-2], s11, v[0])
        s12 = sig[12] = r[5]
        row(c, s12, div[2:], [r[i] for i in range(-2, 5)], v[0])

        r[-3] = c.alloc()[0]
        c.xor(r[-3], s12, v[0])
        s13 = sig[13] = r[4]
        row(c, s13, div[2:], [r[i] for i in range(-3, 4)], s13)

        r[-4] = c.alloc()[0]
        c.xor(r[-4], ONE, s13, v[0])
        s14 = sig[14] = r[3]
        row(c, s14, div[2:], [r[i] for i in range(-4, 3)], v[0])

        if mode == "dm1":
            # F1=5, dm1: virtual r[-5] = s[14] ^ v[j-15], 4 free wires!
            # Run j=15 unbundled, bundle j=16..19 (keep j=18,17,16 on 3 wires, 1 free for j=19) + erase(r[-4])!
            s15 = sig[15] = r[2]
            tgt15 = [r[i] for i in range(-4, 2)]  # 6 wires
            pos15 = len(c.ops)
            w15 = _compute_dm1_cout(c, s15, s14, div[1], div[2])  # v[0], v[1]
            for z in tgt15: c.xor(z, ONE, s15)
            d15 = NW.fwd(c, div[3:] + [None], tgt15, w15)
            for z in tgt15: c.xor(z, ONE, s15)
            _erase_dm1_cout(c, s15, s14, div[1], div[2], w15)

            def undo_j15(d15=d15):
                wr = _compute_dm1_cout(c, s15, s14, div[1], div[2])
                for z in tgt15: c.xor(z, ONE, s15)
                c.flip(tgt15)
                NW.game_add(c, div[3:] + [None], tgt15, wr, d15, len(c.free))
                c.flip(tgt15)
                for z in tgt15: c.xor(z, ONE, s15)
                _erase_dm1_cout(c, s15, s14, div[1], div[2], wr)

            c.install(pos15, undo_j15)

            bundle_start = len(c.ops)
            debts_dm = {}
            for j in (16, 17, 18):
                sj = sig[j] = r[17 - j]
                tgt = [r[i] for i in range(-4, 17 - j)]  # len 5, 4, 3
                c_in = div[j - 14]   # v[1], v[2], v[3]
                a_lo = div[j - 13]   # v[2], v[3], v[4]
                src_hi = div[j - 12:] + [None]
                w_c = _compute_dm1_cout(c, sj, s14, c_in, a_lo)
                for z in tgt: c.xor(z, ONE, sj)
                debts_dm[j] = NW.fwd(c, src_hi, tgt, w_c)
                for z in tgt: c.xor(z, ONE, sj)
                _erase_dm1_cout(c, sj, s14, c_in, a_lo, w_c)

            # j = 19 (t = -11, p = -5): c_in = v[4], a_lo = v[5], bit -4 has ONE, bit -3 has None
            s19 = sig[19] = r[-2]

            def do_j19_f5_dm1():
                w19 = _compute_dm1_cout(c, s19, s14, div[5], div[6])  # v[4], v[5]
                c.xor(r[-4], ONE, s19)
                c.xor(r[-3], r[-4], w19)
                c.ccx(r[-4], w19, r[-3])
                c.xor(r[-4], ONE, s19)
                _erase_dm1_cout(c, s19, s14, div[5], div[6], w19)

            do_j19_f5_dm1()
            sig[20] = r[-3]
            b_rm4 = c.hmr(r[-4])
            c.free_([r[-4]])

            def restore_f5_dm1():
                c.reclaim([r[-4]])
                # After j=14: r[-4] = 1 ^ s[13] ^ v[1]
                c.xor(r[-4], ONE, s13, div[2])
                # Replay j=15 on r[-4]: r[-4] ^= v[2] ^ v[0] ^ ((1^s15^s14)&(v[1]^v[0]))
                c.xor(r[-4], div[3], div[1])
                c.cx(s14, s15); c.x(s15); c.cx(div[1], div[2])
                c.ccx(s15, div[2], r[-4])
                c.cx(div[1], div[2]); c.x(s15); c.cx(s14, s15)
                kept = {}
                for j in (16, 17, 18):
                    sj = sig[j]
                    c_in = div[j - 14]; a_lo = div[j - 13]; src0 = div[j - 12]
                    wj = _compute_dm1_cout(c, sj, s14, c_in, a_lo)
                    c.xor(r[-4], wj, src0)
                    kept[j] = wj
                c.z(r[-4], b_rm4)
                do_j19_f5_dm1()
                for j in (18, 17, 16):
                    sj = sig[j]
                    tgt = [r[i] for i in range(-4, 17 - j)]
                    c_in = div[j - 14]; a_lo = div[j - 13]; src_hi = div[j - 12:] + [None]
                    wj = kept[j]; dj = debts_dm[j]
                    for z in tgt: c.xor(z, ONE, sj)
                    c.flip(tgt)
                    NW.game_add(c, src_hi, tgt, wj, dj, len(c.free))
                    c.flip(tgt)
                    for z in tgt: c.xor(z, ONE, sj)
                    _erase_dm1_cout(c, sj, s14, c_in, a_lo, wj)

            c.install(bundle_start, restore_f5_dm1)
        else:
            # F1=5, mux: physical r[-5] = s[14] ^ v[0] (3 free wires!)
            r[-5] = c.alloc()[0]
            c.xor(r[-5], s14, v[0])
            s15 = sig[15] = r[2]
            win15 = [r[i] for i in range(-5, 2)]
            for w in win15: c.xor(w, ONE, s15)
            c.xor(s15, div[0])
            plus(c, [div[0]] + div[2:], [div[1]] + win15, s15)
            c.xor(s15, div[0]); c.cx(s15, div[1])
            for w in win15: c.xor(w, ONE, s15)

            bundle_start = len(c.ops)
            debts_t = {}
            for j in (16, 17, 18):
                t = 8 - j
                s = sig[j] = r[17 - j]
                win = [r[i] for i in range(-5, 17 - j)]
                a, b = div[-7 - t : -5 - t]
                sub = div[-5 - t :]
                for w in win: c.xor(w, ONE, s)
                c.xor(s, a)
                debts_t[j] = NW.fwd(c, [a] + sub, [b] + win, s)
                c.xor(s, a); c.cx(s, b)
                for w in win: c.xor(w, ONE, s)

            s19 = sig[19] = r[-2]
            a19, b19 = div[4], div[5]  # v[3], v[4]

            def do_j19_f5_mux():
                i19 = len(c.ops)
                c.cx(a19, b19)
                h19 = c.and_compute(s19, b19)
                c.xor(h19, a19)
                for w in (r[-5], r[-4]): c.xor(w, ONE, s19)
                c.cx(h19, div[6]); c.cx(h19, r[-5])
                c1 = c.and_compute(div[6], r[-5])
                c.cx(h19, c1)
                c.cx(h19, r[-5]); c.cx(h19, div[6])
                undo19 = c.mirror(c.ops[i19:])
                c.xor(r[-3], r[-4], c1)
                c.ccx(r[-4], c1, r[-3])
                c.ops.extend(undo19)
                c.free_([c1, h19])

            do_j19_f5_mux()
            sig[20] = r[-3]
            b_rm5 = c.hmr(r[-5])
            b_rm4 = c.hmr(r[-4])
            c.free_([r[-5], r[-4]])

            def restore_f5_mux():
                c.reclaim([r[-5], r[-4]])
                c.xor(r[-5], s14, v[0])
                c.xor(r[-4], ONE, s13, div[2])
                # 3 free wires: keep h18 (1 wire), leaving 2 wires for do_j19_f5_mux!
                kept = {}
                for j in range(15, 19):
                    t = 8 - j
                    sj = sig[j]
                    a, b = div[-7 - t : -5 - t]
                    src0, src1 = div[-5 - t], div[-4 - t]
                    for w in (r[-5], r[-4]): c.xor(w, ONE, sj)
                    if a == ONE:
                        c.x(b); hj = c.and_compute(sj, b); c.x(b); c.x(hj)
                    else:
                        c.cx(a, b); hj = c.and_compute(sj, b); c.cx(a, b); c.cx(a, hj)
                    c.cx(hj, src0); c.cx(hj, r[-5])
                    c.ccx(src0, r[-5], r[-4])
                    c.xor(r[-4], src1, hj)
                    c.cx(hj, r[-5]); c.cx(hj, src0)
                    c.xor(r[-5], src0, hj)
                    for w in (r[-5], r[-4]): c.xor(w, ONE, sj)
                    if j == 18:
                        kept[j] = hj
                    else:
                        if a == ONE:
                            c.x(hj); c.x(b); c.and_erase(sj, b, hj); c.x(b)
                        else:
                            c.cx(a, hj); c.cx(a, b); c.and_erase(sj, b, hj); c.cx(a, b)
                c.z(r[-5], b_rm5); c.z(r[-4], b_rm4)
                do_j19_f5_mux()
                for j in (18, 17, 16):
                    t = 8 - j
                    s = sig[j]
                    win = [r[i] for i in range(-5, 17 - j)]
                    a, b = div[-7 - t : -5 - t]
                    sub = div[-5 - t :]
                    dj = debts_t[j]
                    if j in kept:
                        wj = kept[j]
                        for w in win: c.xor(w, ONE, s)
                        c.flip(win)
                        if 1 in dj: c.z(wj, dj[1])
                        NW.game_add(c, sub, win, wj, {k - 1: m for k, m in dj.items() if k > 1}, len(c.free))
                        c.flip(win)
                        for w in win: c.xor(w, ONE, s)
                        c.cx(a, wj); c.cx(a, b); c.and_erase(s, b, wj); c.cx(a, b)
                    else:
                        for w in win: c.xor(w, ONE, s)
                        c.cx(s, b); c.xor(s, a)
                        c.flip([b] + win)
                        NW.game_add(c, [a] + sub, [b] + win, s, dj, len(c.free))
                        c.flip([b] + win)
                        c.xor(s, a)
                        for w in win: c.xor(w, ONE, s)

            c.install(bundle_start, restore_f5_mux)

    c.x(sig[1])
    return [sig[i] for i in range(20, 0, -1)]


def div2_from_D20_m6(c, D, v, mode="dm1"):
    """Emit m=6 DIV2 taking 20-bit signed D directly in-place (ZERO sign-copy wire!).
    Live at entry: 20 (D) + 6 (v) + 4 (k) = 30 -> 5 free wires!
    Returns P: 20 wires LSB..MSB (same wire list as D, with D[:-1] flipped).
    """
    assert len(D) == 20 and len(v) == 6 and mode in ("dm1", "mux18", "mux19", "f2_0m", "f2_0d")
    c.tag("DIV2")
    u = dict(enumerate(D))  # u[0..19], u[19] = z[1]
    div = [ONE] + list(v) + [ONE]  # 8 bits

    if mode in ("f2_0m", "f2_0d"):
        # F2 = 0: j = 1..12 standard, j = 13..19 at p = 0 (ZERO u[-1], ZERO DIV2_LOW!)
        for j in range(1, 13):
            sh = 11 - j
            lo = sh if sh >= 0 else 0
            s = u[20 - j]
            win = [u[i] for i in range(lo, 20 - j)]
            cin = None if j <= 11 else s
            row(c, s, div[lo - sh:], win, cin)
        for j in range(13, 20):
            sh = 11 - j  # -2..-8
            s = u[20 - j]
            win = [u[i] for i in range(0, 20 - j)]  # len 7..1
            sub = div[-sh:]  # len 6..0
            if mode == "f2_0d":
                cin = div[-1 - sh]  # dig(-1)
                if len(win) == 1:
                    # 1-bit update on u[0] with sub=[], cin=v[5] -> u[0] ^= (1^s)^... wait!
                    # Check: at j=19, t=-8, p=0 -> T = d>>8 = 0, cin = dig(-1) = d[7] = ONE!
                    # V_next = V - (1 - 2*s) * 1 -> u[0] ^= 1! Wait: check sign!
                    # If V >= 0 (s=0), V - 1 flips bit 0; if V < 0 (s=1), V + 1 flips bit 0!
                    # Wait: check bit 0 of V_next: V_next[0] = V[0] ^ 1 ALWAYS! (0 T!)
                    c.x(u[0])
                else:
                    row(c, s, sub, win, cin)
            else:
                a, b = div[-2 - sh], div[-1 - sh]
                if len(win) == 1:
                    # a = v[5], b = ONE, sub = [] -> u[0] ^= mux(s, ONE, v[5]) = v[5] | s!
                    c.xor(u[0], a)
                    c.x(a); c.ccx(s, a, u[0]); c.x(a)
                else:
                    for w_i in win: c.xor(w_i, ONE, s)
                    c.xor(s, a)
                    plus(c, [a] + sub, [b] + win, s)
                    c.xor(s, a); c.cx(s, b)
                    for w_i in win: c.xor(w_i, ONE, s)
        c.flip(D[:-1])
        return list(D)

    # F2 = 1: j = 1..13 (j = 1 uses standard row since D is 20b -> +1.0 T vs undo_first, 0 extra wire!)
    for j in range(1, 14):
        sh = 11 - j
        lo = sh if sh >= 0 else 0
        s = u[20 - j]
        win = [u[i] for i in range(lo, 20 - j)]
        cin = None if j <= 11 else (s if j == 12 else div[1])
        row(c, s, div[lo - sh:], win, cin)

    u7 = u[7]

    if mode == "dm1":
        # j = 14..18 (virtual u[-1] = u[7] ^ v[j - 14], 5 free wires -> 0 ghosts, ZERO DIV2_LOW!)
        for j in range(14, 19):
            sj = u[20 - j]
            tgt = [u[i] for i in range(0, 20 - j)]
            c_in = div[j - 13]   # v[0..4]
            a_lo = div[j - 12]   # v[1..5]
            src_hi = div[j - 11:] + [None]
            pos_j = len(c.ops)
            w_c = _compute_dm1_cout(c, sj, u7, c_in, a_lo)
            for z in tgt: c.xor(z, ONE, sj)
            dj = NW.fwd(c, src_hi, tgt, w_c)
            for z in tgt: c.xor(z, ONE, sj)
            _erase_dm1_cout(c, sj, u7, c_in, a_lo, w_c)

            def undo_dm1_j(sj=sj, tgt=tgt, c_in=c_in, a_lo=a_lo, src_hi=src_hi, dj=dj):
                wr = _compute_dm1_cout(c, sj, u7, c_in, a_lo)
                for z in tgt: c.xor(z, ONE, sj)
                c.flip(tgt)
                NW.game_add(c, src_hi, tgt, wr, dj, len(c.free))
                c.flip(tgt)
                for z in tgt: c.xor(z, ONE, sj)
                _erase_dm1_cout(c, sj, u7, c_in, a_lo, wr)

            c.install(pos_j, undo_dm1_j)

        # j = 19 (1 CCX = 2.00 T!)
        s19 = u[1]
        c.cx(v[5], u[0])
        c.cx(u7, s19); c.x(s19); c.x(v[5])
        c.ccx(s19, v[5], u[0])
        c.x(v[5]); c.x(s19); c.cx(u7, s19)
    else:
        # mux18 or mux19: allocate physical u[-1] = u[7] ^ v[0] (4 free wires)
        # Bundle j = 16..19 (keep j=18, 17, 16 on 3 wires, 1 free for j=19)!
        u[-1] = c.alloc()[0]
        c.xor(u[-1], u7, v[0])
        for j in (14, 15):
            sh = 11 - j; s = u[20 - j]; win = [u[i] for i in range(-1, 20 - j)]
            sub = div[-1 - sh:]; a, b = div[-3 - sh], div[-2 - sh]
            for w_i in win: c.xor(w_i, ONE, s)
            c.xor(s, a); plus(c, [a] + sub, [b] + win, s); c.xor(s, a); c.cx(s, b)
            for w_i in win: c.xor(w_i, ONE, s)

        bundle_start = len(c.ops)
        debts2 = {}
        keep_js = [18, 17, 16]
        for j in (16, 17, 18):
            sh = 11 - j; s = u[20 - j]; win = [u[i] for i in range(-1, 20 - j)]
            sub = div[-1 - sh:]; a, b = div[-3 - sh], div[-2 - sh]
            for w_i in win: c.xor(w_i, ONE, s)
            c.xor(s, a); debts2[j] = NW.fwd(c, [a] + sub, [b] + win, s); c.xor(s, a); c.cx(s, b)
            for w_i in win: c.xor(w_i, ONE, s)

        s19 = u[1]; x19, y19 = u[-1], u[0]; a19, b19 = div[5], div[6]
        if mode == "mux18":
            def do_j19():
                c.xor(x19, ONE, s19); c.xor(y19, x19, b19); c.ccx(x19, b19, y19); c.xor(x19, ONE, s19)
        else:
            def do_j19():
                i19 = len(c.ops)
                c.cx(a19, b19); h19 = c.and_compute(s19, b19); c.xor(h19, a19); c.xor(x19, ONE, s19)
                undo19 = c.mirror(c.ops[i19:])
                c.xor(y19, x19, h19); c.ccx(x19, h19, y19); c.ops.extend(undo19); c.free_([h19])

        do_j19()
        b_um1 = c.hmr(u[-1])
        c.free_([u[-1]])

        def restore_div2():
            c.reclaim([u[-1]])
            c.xor(u[-1], u7, v[0])
            kept = {}
            for j in range(14, 19):
                pos = j - 12; a, b = div[pos - 2], div[pos - 1]; sj = u[20 - j]
                if j in keep_js:
                    c.xor(b, a); wj = c.and_compute(sj, b); c.xor(b, a); c.xor(wj, a)
                    c.xor(u[-1], wj, div[pos]); kept[j] = wj
                else:
                    c.xor(u[-1], a, div[pos]); c.xor(b, a); c.ccx(sj, b, u[-1]); c.xor(b, a)
            c.z(u[-1], b_um1)
            do_j19()
            for j in keep_js:
                sh = 11 - j; s = u[20 - j]; win = [u[i] for i in range(-1, 20 - j)]
                sub = div[-1 - sh:]; a, b = div[-3 - sh], div[-2 - sh]
                wj = kept[j]; dj = debts2[j]
                for w_i in win: c.xor(w_i, ONE, s)
                c.flip(win)
                if 1 in dj: c.z(wj, dj[1])
                NW.game_add(c, sub, win, wj, {k - 1: m for k, m in dj.items() if k > 1}, len(c.free))
                c.flip(win)
                for w_i in win: c.xor(w_i, ONE, s)
                c.xor(wj, a); c.xor(b, a); c.and_erase(s, b, wj); c.xor(b, a)

        c.install(bundle_start, restore_div2)

    c.flip(D[:-1])
    return list(D)


def self_test():
    import full_domain_verify as FD
    from phase1_screen import div1_lin_m6, div2_m6, SN0
    rng = np.random.default_rng(2026)
    xs = np.concatenate([
        np.arange(1, 300, dtype=np.int64),
        rng.integers(1, 3133453, 2000, dtype=np.int64),
    ])
    k, n, q, dl = FD.norm_root_full_m(xs, 6, small_n=SN0)
    v_val = q - 64

    print("=== VERIFYING Q=35 m=6 DIV1_lin (rows=19, D=20b) ON TAPE(35) ===", flush=True)
    D_cache = {}
    for F1, mode, mu in [(4, "dm1", 0), (4, "mux", 19), (5, "dm1", 0), (5, "mux", 19)]:
        c = Tape(35)
        c.reclaim(range(22, 26))  # 26 live: delta(0..15), v(16..21), k(22..25) -> 9 free
        D_wires = div1_lin_m6_r19(c, list(range(16)), list(range(16, 22)), F1=F1, mode=mode)
        assert len(D_wires) == 20 and c.peak <= 35 and len(c.free) == 5, (len(D_wires), c.peak, len(c.free))
        s = c.summary()
        fwd_t, rev_t = s[0][3], s[0][4]
        _, D_ref, w1, _ = div1_lin_m6(q, dl, F1=F1, rows=19, mux_upto=mu)
        assert not w1
        D_cache[(F1, mode)] = D_ref
        undo = c.rev(c.ops)
        for seed in (1, 2, 3):
            sim = K.Sim(len(xs), 35, seed=seed)
            sim.set_word(range(16), dl & ((1 << 16) - 1))
            sim.set_word(range(16, 22), v_val)
            start_q = sim.q.copy()
            sim.run(c.ops)
            D_got = np.zeros(len(xs), dtype=np.int64)
            for bi, w in enumerate(D_wires):
                D_got |= sim.q[w].astype(np.int64) << bi
            D_got = np.where(D_got >= (1 << 19), D_got - (1 << 20), D_got)
            assert np.array_equal(D_got, D_ref), f"DIV1 F1={F1} {mode} MISMATCH!"
            sim.run(undo)
            assert np.array_equal(sim.q, start_q) and not np.any(sim.sign)
        print(f"  PASS DIV1_lin F1={F1} {mode:3s}: peak={c.peak} fwd={fwd_t:6.2f} rev={rev_t:6.2f} TOT={fwd_t+rev_t:6.2f} T (vs j61 345.75 -> {fwd_t+rev_t-345.75:+7.2f} T!)", flush=True)

    print("\n=== VERIFYING Q=35 m=6 DIV2_from_D20 (rows=19, P=20b) ON TAPE(35) ===", flush=True)
    D_in = D_cache[(4, "dm1")]
    for mode, F2, mu in [("dm1", 1, 0), ("mux18", 1, 18), ("mux19", 1, 19), ("f2_0d", 0, 0), ("f2_0m", 0, 19)]:
        c = Tape(35)
        c.reclaim(range(22, 30))  # 30 live: D(0..19), v(20..25), k(26..29) -> 5 free
        D_wires = list(range(20)); v_wires = list(range(20, 26))
        P_wires = div2_from_D20_m6(c, D_wires, v_wires, mode=mode)
        assert len(P_wires) == 20 and c.peak <= 35 and len(c.free) == 5, (len(P_wires), c.peak, len(c.free))
        s = c.summary()
        fwd_t, rev_t = s[0][3], s[0][4]
        _, P_ref, w2 = div2_m6(q, D_in, 20, 0, F2=F2, mux_upto=mu)
        assert not w2
        undo = c.rev(c.ops)
        for seed in (1, 2, 3):
            sim = K.Sim(len(xs), 35, seed=seed)
            sim.set_word(D_wires, D_in & ((1 << 20) - 1))
            sim.set_word(v_wires, v_val)
            start_q = sim.q.copy()
            sim.run(c.ops)
            P_got = np.zeros(len(xs), dtype=np.int64)
            for bi, w in enumerate(P_wires):
                P_got |= sim.q[w].astype(np.int64) << bi
            P_got = np.where(P_got >= (1 << 19), P_got - (1 << 20), P_got)
            assert np.array_equal(P_got, P_ref), f"DIV2 {mode} MISMATCH! max={np.max(np.abs(P_got-P_ref))}"
            sim.run(undo)
            assert np.array_equal(sim.q, start_q) and not np.any(sim.sign)
        print(f"  PASS DIV2_D20 {mode:5s}: peak={c.peak} fwd={fwd_t:6.2f} rev={rev_t:6.2f} TOT={fwd_t+rev_t:6.2f} T (vs o35_div2 240.50 -> {fwd_t+rev_t-240.50:+6.2f} T!)", flush=True)


if __name__ == "__main__":
    self_test()
