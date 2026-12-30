# SPDX-License-Identifier: Apache-2.0
"""Exact zero-wrap linear DIV1_lin (delta / d) on Tape(36) for m=7, rows=18, D=19b.

Supports:
  - F1=5, dm1_1ms (centered j=11 cin=1^s11 + telescoping virtual r[-5] -> 237.00 T, Pareto winner!)
  - F1=5, dm1     (telescoping virtual r[-5], bundled j=13..18 + r[-4] erase -> 237.00 T)
  - F1=5, mux     (standard physical r[-5], bundled j=13..18 + r[-4,-5] erase -> 258.50 T)
  - F1=4, dm1     (telescoping virtual r[-4], ZERO wires below D[0] -> 223.00 T)
  - F1=4, mux     (physical r[-4], bundled j=12..18 + r[-4] erase -> 240.50 T)

Exploits exact zero-Toffoli bottom bits at j=7..10 (r[-1]..r[-4] start as 0/1 constants),
plus undo_first at j=1 (constant top bit after framing).
"""
from __future__ import annotations

import os, sys
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
SKIP = HERE.parent / "council58" / "skip"
for _p in (SKIP, SKIP / "vendor"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from core import Tape, ONE, NW, K, plus, row
from front import _compute_s_carry, _erase_s_carry


def _emit_j1_undo_first(c, div, s1, win1):
    """Exact DIV1_lin j=1 (10-bit win1, top bit == s1 initially -> constant 1 after framing!)."""
    for z in win1:
        c.xor(z, ONE, s1)
    pos = len(c.ops)
    debts = NW.fwd(c, div, win1, None)

    def undo_first(win=win1, debts=debts, div=div):
        top = win[-1]
        bit = c.hmr(top)
        c.neg(bit)
        c.free_([top])
        low = win[:-1]  # 9 wires: bits 0..8
        c.flip(low)
        # div[0] == ONE, cin == None -> c1 = ~low[0] (free alias!)
        c.x(low[0])
        cw = {1: ("w", low[0], 1)}
        for i in range(1, 9):
            NW._xor_src(c, div[i], low[i])
            NW._xor_lit(c, cw[i], low[i])
            if i < 8:
                p = _compute_s_carry(c, NW, div[i], low[i], cw[i], debts.get(i + 1))
                cw[i + 1] = ("w", p, 0)
        # Top bit carry c9 = MAJ(div[8]=ONE, low[8], cw[8]) = 1 ^ (~cw[8] & ~low[8])
        t = cw[8][1]
        c.z(t, bit)
        c.x(t); c.x(low[8])
        c.cz(t, low[8], bit)
        c.x(t); c.x(low[8])
        for i in range(7, 0, -1):
            _erase_s_carry(c, NW, div[i], low[i], cw[i], cw[i + 1][1])
        c.flip(low)
        c.reclaim([top])
        c.x(top)

    c.install(pos, undo_first)
    for z in win1:
        c.xor(z, ONE, s1)


def _compute_dm1_cout(c, sj, s_ref, c_in, a_lo, w_dst=None):
    """Compute c_out = c_in ^ ((1 ^ sj ^ s_ref) & (a_lo ^ c_in)) in 1 AND.
    a_lo may be ONE (at the very last row if needed) or a wire; c_in is always a wire.
    """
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


def div1_lin(c, delta, v, F1=5, mode="dm1"):
    """Emit zero-wrap linear DIV1_lin (delta / d) on m=7, rows=18 -> 19-bit signed D.

    Args:
      c: Tape(36) with 27 live wires (15 delta, 7 v, 4 F, 1 rare) -> 9 free fwd, 10 free rev.
      delta: 15 wires (LSB..MSB = r[0..14]).
      v: 7 wires (v[0..6], so d = [ONE] + v + [ONE]).
      F1: 4 or 5.
      mode: 'dm1' or 'mux'.

    Returns:
      D: 19 wires LSB..MSB representing signed 19-bit -(delta/d) * 2^12
         (D[18] = ~s[1], D[17..0] = s[2..19]).
    """
    assert F1 in (4, 5) and mode in ("dm1", "dm1_1ms", "mux")
    c.tag("DIV1")
    r = dict(enumerate(delta))  # 0..14
    div = [ONE] + list(v) + [ONE]  # 9 bits: div[0]=1, div[1..7]=v[0..6], div[8]=1
    sig = {}

    # Allocate sign copy r[15] = r[14] (s[1])
    r[15] = c.alloc()[0]
    c.cx(r[14], r[15])
    sig[1] = r[15]

    # j = 1 (t = 5): undo_first (15.00 T)
    _emit_j1_undo_first(c, div, sig[1], [r[i] for i in range(5, 15)])

    # j = 2..6 (t = 4, 3, 2, 1, 0): exact 10-bit rows, C_rev = 9 -> 0 ghosts (16.00 T each)
    for j in range(2, 7):
        t = 6 - j
        s = sig[j] = r[16 - j]
        row(c, s, div, [r[i] for i in range(t, 16 - j)], None)

    # j = 7 (t = -1): r[-1] starts 0 -> becomes 1 (constant!), carry into bit 0 = 1 ^ s[7]
    s7 = sig[7] = r[9]
    win7 = [r[i] for i in range(0, 9)]
    for w in win7:
        c.xor(w, ONE, s7)
    c.x(s7)
    plus(c, div[1:], win7, s7)
    c.x(s7)
    for w in win7:
        c.xor(w, ONE, s7)

    # j = 8 (t = -2): r[-2]=0->1, r[-1]=1->s[8]^v[0], carry into bit 0 = v[0]! (8-bit win -> 14.00 T!)
    s8 = sig[8] = r[8]
    row(c, s8, div[2:], [r[i] for i in range(0, 8)], v[0])

    # j = 9 (t = -3): allocate r[-1] = s[8]^v[0]; r[-3]=0->1, r[-2]=1->s[9]^v[0], carry into -1 = v[0]!
    r[-1] = c.alloc()[0]
    c.xor(r[-1], s8, v[0])
    s9 = sig[9] = r[7]
    row(c, s9, div[2:], [r[i] for i in range(-1, 7)], v[0])

    if F1 == 4:
        # j = 10 (t = -4 == p_cut - 1, p = -3, cin = s[10]):
        # r[-3] starts 1 -> becomes 1^s[10]^v[0], carry into -2 = s[10] (0 T for bit -3!)
        r[-2] = c.alloc()[0]
        c.xor(r[-2], s9, v[0])
        s10 = sig[10] = r[6]
        row(c, s10, div[2:], [r[i] for i in range(-2, 6)], s10)

        # j = 11 (t = -5 == p_cut - 2, p = -3, cin = v[0]):
        # allocate r[-3] = 1 ^ s[10] ^ v[0]
        r[-3] = c.alloc()[0]
        c.xor(r[-3], ONE, s10, v[0])
        s11 = sig[11] = r[5]
        row(c, s11, div[2:], [r[i] for i in range(-3, 5)], v[0])

        if mode == "dm1":
            # j = 12..17 (t = -6..-11, virtual r[-4] = s[11] ^ v[j-12], ZERO wires below D[0]!)
            for j in range(12, 18):
                sj = sig[j] = r[16 - j]
                tgt = [r[i] for i in range(-3, 16 - j)]
                c_in = div[j - 11]   # v[0]..v[5]
                a_lo = div[j - 10]   # v[1]..v[6]
                src_hi = div[j - 9:] + [None]
                pos_j = len(c.ops)
                w_c = _compute_dm1_cout(c, sj, s11, c_in, a_lo)
                for z in tgt:
                    c.xor(z, ONE, sj)
                dj = NW.fwd(c, src_hi, tgt, w_c)
                for z in tgt:
                    c.xor(z, ONE, sj)
                _erase_dm1_cout(c, sj, s11, c_in, a_lo, w_c)

                def undo_dm1_j(sj=sj, tgt=tgt, c_in=c_in, a_lo=a_lo, src_hi=src_hi, dj=dj):
                    wr = _compute_dm1_cout(c, sj, s11, c_in, a_lo)
                    for z in tgt:
                        c.xor(z, ONE, sj)
                    c.flip(tgt)
                    NW.game_add(c, src_hi, tgt, wr, dj, len(c.free))
                    c.flip(tgt)
                    for z in tgt:
                        c.xor(z, ONE, sj)
                    _erase_dm1_cout(c, sj, s11, c_in, a_lo, wr)

                c.install(pos_j, undo_dm1_j)

            # j = 18 (t = -12, virtual r[-4], 1-bit update on r[-3] -> 1 CCX = 2.00 T!)
            # Bit -4 has a_lo = div[8] = ONE, c_in = div[7] = v[6]; bit -3 has src = None!
            # So r[-3] ^= c_out(18) = v[6] ^ ((1 ^ s18 ^ s11) & (1 ^ v[6]))!
            s18 = sig[18] = r[-2]
            c.cx(v[6], r[-3])
            c.cx(s11, s18); c.x(s18); c.x(v[6])
            c.ccx(s18, v[6], r[-3])
            c.x(v[6]); c.x(s18); c.cx(s11, s18)
            sig[19] = r[-3]
        else:
            # F1=4, mode='mux': allocate physical r[-4] = s[11] ^ v[0], bundle j=14..18 + erase(r[-4])!
            r[-4] = c.alloc()[0]
            c.xor(r[-4], s11, v[0])
            # Free wires: fwd=4, rev=5 -> keep_count = 4 (keep j=17,16,15,14)!
            # Run j=12, 13 normally
            for j in (12, 13):
                t = 6 - j
                s = sig[j] = r[16 - j]
                win = [r[i] for i in range(-4, 16 - j)]
                a, b = div[-6 - t : -4 - t]
                sub = div[-4 - t :]
                for w in win: c.xor(w, ONE, s)
                c.xor(s, a)
                plus(c, [a] + sub, [b] + win, s)
                c.xor(s, a); c.cx(s, b)
                for w in win: c.xor(w, ONE, s)

            bundle_start = len(c.ops)
            debts_t = {}
            keep_js = [17, 16, 15, 14]
            for j in (14, 15, 16, 17):
                t = 6 - j
                s = sig[j] = r[16 - j]
                win = [r[i] for i in range(-4, 16 - j)]
                a, b = div[-6 - t : -4 - t]
                sub = div[-4 - t :]
                for w in win: c.xor(w, ONE, s)
                c.xor(s, a)
                debts_t[j] = NW.fwd(c, [a] + sub, [b] + win, s)
                c.xor(s, a); c.cx(s, b)
                for w in win: c.xor(w, ONE, s)

            # j = 18 (t = -12, p = -4): a = div[6] = v[5], b = div[7] = v[6], sub = [ONE]
            s18 = sig[18] = r[-2]
            x18, y18 = r[-4], r[-3]
            a18, b18 = div[6], div[7]

            def do_j18():
                i18 = len(c.ops)
                c.cx(a18, b18)
                h18 = c.and_compute(s18, b18)
                c.xor(h18, a18)
                c.xor(x18, ONE, s18)
                undo18 = c.mirror(c.ops[i18:])
                # carry out of bit -4 into bit -3: MAJ(div[8]=ONE? No! bit -4 has div[8]=ONE, bit -3 has None!)
                # Wait: at j=18 (t=-12, p=-4), shift_d = 8 -> T at bit -4 is d>>8 = div[8] = ONE!
                # Bit -4 adds ONE + h18 into x18 (framed): sum = x18 ^ 1 ^ h18, carry = MAJ(1, x18, h18) = x18 | h18 = x18 ^ h18 ^ (x18 & h18)!
                # Wait: at bit -3, src = None! So y18 ^= carry(bit -4) = x18 ^ h18 ^ (x18 & h18)!
                c.xor(y18, x18, h18)
                c.ccx(x18, h18, y18)
                c.ops.extend(undo18)
                c.free_([h18])

            do_j18()
            sig[19] = r[-3]
            b_rm4 = c.hmr(r[-4])
            c.free_([r[-4]])

            def restore_f4_mux():
                c.reclaim([r[-4]])
                c.xor(r[-4], s11, v[0])
                kept = {}
                for j in range(12, 18):
                    pos = j - 10  # 2..7
                    a, b = div[pos - 2], div[pos - 1]
                    sj = sig[j]
                    if j in keep_js:
                        c.xor(b, a); wj = c.and_compute(sj, b); c.xor(b, a); c.xor(wj, a)
                        c.xor(r[-4], wj, div[pos]); kept[j] = wj
                    else:
                        c.xor(r[-4], a, div[pos]); c.xor(b, a); c.ccx(sj, b, r[-4]); c.xor(b, a)
                c.z(r[-4], b_rm4)
                do_j18()
                for j in keep_js:
                    t = 6 - j
                    s = sig[j]
                    win = [r[i] for i in range(-4, 16 - j)]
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
        # j = 10 (t = -4 >= p_cut = -4): allocate r[-2]=s[9]^v[0]; r[-4]=0->1, r[-3]=1->s[10]^v[0], carry into -2 = v[0]!
        r[-2] = c.alloc()[0]
        c.xor(r[-2], s9, v[0])
        s10 = sig[10] = r[6]
        row(c, s10, div[2:], [r[i] for i in range(-2, 6)], v[0])

        # j = 11 (t = -5 == p_cut - 1, p = -4, cin = s[11] or 1^s[11]):
        # allocate r[-3]=s[10]^v[0]
        #   mode='dm1'/'mux': cin=s[11]   -> r[-4] starts 1 -> becomes 1^s[11]^v[0], carry into -3 = s[11]!
        #   mode='dm1_1ms'  : cin=1^s[11] -> r[-4] starts 1 -> becomes s[11]^v[0],   carry into -3 = v[0]!
        r[-3] = c.alloc()[0]
        c.xor(r[-3], s10, v[0])
        s11 = sig[11] = r[5]
        if mode == "dm1_1ms":
            row(c, s11, div[2:], [r[i] for i in range(-3, 5)], v[0])
            r[-4] = c.alloc()[0]
            c.xor(r[-4], s11, v[0])
        else:
            row(c, s11, div[2:], [r[i] for i in range(-3, 5)], s11)
            r[-4] = c.alloc()[0]
            c.xor(r[-4], ONE, s11, v[0])

        # j = 12 (t = -6 == p_cut - 2, p = -4, cin = v[0]):
        s12 = sig[12] = r[4]
        row(c, s12, div[2:], [r[i] for i in range(-4, 4)], v[0])

        if mode in ("dm1", "dm1_1ms"):
            # F1=5, dm1: r[-5] is VIRTUAL (telescopes to s[12] ^ v[j-13] before j=13..18)!
            # We ONLY have r[-4] below D[0]=r[-3] -> bundle j=13..18 + erase(r[-4])!
            # Free wires at j=13: 5 rev (4 fwd). Keep ALL 5 cout(13..17) on the 5 free wires in reverse -> 0 extra T for r[-4] erase!
            # Wait: j=18 needs 1 free wire for cout(18) (or direct CCX!), so keep 4 couts (14..17) and replay j=13 on r[-4] (1 CCX)
            # OR check: at j=18, r[-4] IS NOT MODIFIED (only read into r[-3]), AND cout(18) = v[5] ^ ((1^s18^s12)&(v[6]^v[5]))
            # Wait: can we keep j=14..17 (4 wires) leaving 1 free wire for j=18? YES! (5 - 4 = 1 free wire for j=18!)
            # Even better: does j=18 need a free wire? j=18 adds [v[6], ONE] + cout(18) into [r[-4], r[-3]] -> 1 wire for cout(18)!
            # So keeping j=14..17 (4 wires) leaves 1 free wire for j=18, and j=13 runs unbundled (14 T) + 1 CCX replay (1 T)!
            # Wait: let's check j=13 unbundled vs bundled!
            # If j=13 unbundled: j=13 = 14 T; replay j=13 on r[-4] = 1 T (CCX into r[-4]); total = 15 T!
            # What if we keep ALL 5 (j=13..17) and do j=18 with 0 free wires? Can j=18 do MAJ(v6, r[-4]_f, cout18) into r[-3] with 0 free wires?
            # No, cout18 itself is a product (1^s18^s12)&(v6^v5) unless we inline it (degree 3!). So 4 kept (j=14..17) is cleaner & exact!
            # Let's emit j = 13 unbundled first:
            s13 = sig[13] = r[3]
            tgt13 = [r[i] for i in range(-4, 3)]  # 7 wires
            pos13 = len(c.ops)
            w13 = _compute_dm1_cout(c, s13, s12, div[1], div[2])  # v[0], v[1]
            for z in tgt13: c.xor(z, ONE, s13)
            d13 = NW.fwd(c, div[3:] + [None], tgt13, w13)
            for z in tgt13: c.xor(z, ONE, s13)
            _erase_dm1_cout(c, s13, s12, div[1], div[2], w13)

            def undo_j13(d13=d13):
                wr = _compute_dm1_cout(c, s13, s12, div[1], div[2])
                for z in tgt13: c.xor(z, ONE, s13)
                c.flip(tgt13)
                NW.game_add(c, div[3:] + [None], tgt13, wr, d13, len(c.free))
                c.flip(tgt13)
                for z in tgt13: c.xor(z, ONE, s13)
                _erase_dm1_cout(c, s13, s12, div[1], div[2], wr)

            c.install(pos13, undo_j13)

            # Now bundle j = 14..18 + erase(r[-4])!
            bundle_start = len(c.ops)
            debts_dm = {}
            for j in (14, 15, 16, 17):
                sj = sig[j] = r[16 - j]
                tgt = [r[i] for i in range(-4, 16 - j)]
                c_in = div[j - 12]   # v[1]..v[4]
                a_lo = div[j - 11]   # v[2]..v[5]
                src_hi = div[j - 10:] + [None]
                w_c = _compute_dm1_cout(c, sj, s12, c_in, a_lo)
                for z in tgt: c.xor(z, ONE, sj)
                debts_dm[j] = NW.fwd(c, src_hi, tgt, w_c)
                for z in tgt: c.xor(z, ONE, sj)
                _erase_dm1_cout(c, sj, s12, c_in, a_lo, w_c)

            # j = 18 (t = -12, p = -5): tgt = [r[-4], r[-3]], c_in = v[5], a_lo = v[6], src_hi = [v[6]?, ONE]!
            # Wait: CHECK shift_d for j = 18 (t = -12, p = -5):
            #   bit -5 has d[-5 - (-12)] = d[7] = div[7] = v[6] (a_lo!)
            #   bit -4 has d[-4 - (-12)] = d[8] = div[8] = ONE!
            #   bit -3 has None!
            #   c_in = d[-6 - (-12)] = d[6] = div[6] = v[5]!
            # So in frame (1 ^ s18): bit -4 adds ONE + cout(18) into r[-4]_f, carry into r[-3]_f is r[-4]_f | cout(18)!
            s18 = sig[18] = r[-2]

            def do_j18_f5_dm1():
                w18 = _compute_dm1_cout(c, s18, s12, div[6], div[7])  # v[5], v[6]
                c.xor(r[-4], ONE, s18)
                c.xor(r[-3], r[-4], w18)
                c.ccx(r[-4], w18, r[-3])
                c.xor(r[-4], ONE, s18)
                _erase_dm1_cout(c, s18, s12, div[6], div[7], w18)

            do_j18_f5_dm1()
            sig[19] = r[-3]
            b_rm4 = c.hmr(r[-4])
            c.free_([r[-4]])

            def restore_f5_dm1():
                c.reclaim([r[-4]])
                # Replay r[-4] from its value before j=12:
                #   dm1:     r[-4]_before12 = 1 ^ s[11] ^ v[0] -> after j=12: 1 ^ s[11] ^ v[1]
                #   dm1_1ms: r[-4]_before12 = s[11] ^ v[0]     -> after j=12: s[11] ^ v[1]
                if mode == "dm1_1ms":
                    c.xor(r[-4], s11, div[2])
                else:
                    c.xor(r[-4], ONE, s11, div[2])
                # Replay j=13 on r[-4]: r[-4] ^= div[3] ^ cout(13) = v[2] ^ v[0] ^ ((1^s13^s12)&(v[1]^v[0]))
                c.xor(r[-4], div[3], div[1])
                c.cx(s12, s13); c.x(s13); c.cx(div[1], div[2])
                c.ccx(s13, div[2], r[-4])
                c.cx(div[1], div[2]); c.x(s13); c.cx(s12, s13)
                # Replay j=14..17 keeping w14..w17 on 4 of the 5 free wires!
                kept = {}
                for j in (14, 15, 16, 17):
                    sj = sig[j]
                    c_in = div[j - 12]; a_lo = div[j - 11]; src0 = div[j - 10]
                    wj = _compute_dm1_cout(c, sj, s12, c_in, a_lo)
                    c.xor(r[-4], wj, src0)
                    kept[j] = wj
                # Pay r[-4] measurement debt!
                c.z(r[-4], b_rm4)
                # Undo j=18 using the 1 remaining free wire!
                do_j18_f5_dm1()
                # Undo j=17, 16, 15, 14 consuming kept[j]!
                for j in (17, 16, 15, 14):
                    sj = sig[j]
                    tgt = [r[i] for i in range(-4, 16 - j)]
                    c_in = div[j - 12]; a_lo = div[j - 11]; src_hi = div[j - 10:] + [None]
                    wj = kept[j]; dj = debts_dm[j]
                    for z in tgt: c.xor(z, ONE, sj)
                    c.flip(tgt)
                    NW.game_add(c, src_hi, tgt, wj, dj, len(c.free))
                    c.flip(tgt)
                    for z in tgt: c.xor(z, ONE, sj)
                    _erase_dm1_cout(c, sj, s12, c_in, a_lo, wj)

            c.install(bundle_start, restore_f5_dm1)
        else:
            # F1=5, mode='mux': allocate physical r[-5] = s[12] ^ v[0], bundle j=14..18 + erase(r[-4], r[-5])!
            r[-5] = c.alloc()[0]
            c.xor(r[-5], s12, v[0])
            # Free wires: 3 fwd, 4 rev -> run j=13 unbundled, bundle j=14..18 + erase(r[-5], r[-4])!
            s13 = sig[13] = r[3]
            win13 = [r[i] for i in range(-5, 3)]
            a13, b13 = div[0], div[1]  # ONE, v[0]
            for w in win13: c.xor(w, ONE, s13)
            c.xor(s13, a13)
            plus(c, [a13] + div[2:], [b13] + win13, s13)
            c.xor(s13, a13); c.cx(s13, b13)
            for w in win13: c.xor(w, ONE, s13)

            bundle_start = len(c.ops)
            debts_t = {}
            for j in (14, 15, 16, 17):
                t = 6 - j
                s = sig[j] = r[16 - j]
                win = [r[i] for i in range(-5, 16 - j)]
                a, b = div[-7 - t : -5 - t]
                sub = div[-5 - t :]
                for w in win: c.xor(w, ONE, s)
                c.xor(s, a)
                debts_t[j] = NW.fwd(c, [a] + sub, [b] + win, s)
                c.xor(s, a); c.cx(s, b)
                for w in win: c.xor(w, ONE, s)

            # j = 18 (t = -12, p = -5): win = [r[-5], r[-4], r[-3]], a = v[4], b = v[5], sub = [v[6], ONE]
            s18 = sig[18] = r[-2]
            win18 = [r[-5], r[-4], r[-3]]
            a18, b18 = div[5], div[6]
            sub18 = [div[7], div[8]]

            def do_j18_f5_mux():
                # 3-bit carry into r[-3] only (r[-5], r[-4] measured right after, don't update them!)
                i18 = len(c.ops)
                c.cx(a18, b18)
                h18 = c.and_compute(s18, b18)
                c.xor(h18, a18)
                for w in (r[-5], r[-4]): c.xor(w, ONE, s18)
                # c1 = MAJ(v[6], r[-5]_f, h18)
                c.cx(h18, div[7]); c.cx(h18, r[-5])
                c1 = c.and_compute(div[7], r[-5])
                c.cx(h18, c1)
                c.cx(h18, r[-5]); c.cx(h18, div[7])
                undo18 = c.mirror(c.ops[i18:])
                # carry out of bit -4 (src=ONE) into r[-3]: r[-4]_f | c1
                c.xor(r[-3], r[-4], c1)
                c.ccx(r[-4], c1, r[-3])
                c.ops.extend(undo18)
                c.free_([c1, h18])

            do_j18_f5_mux()
            sig[19] = r[-3]
            b_rm5 = c.hmr(r[-5])
            b_rm4 = c.hmr(r[-4])
            c.free_([r[-5], r[-4]])

            def restore_f5_mux():
                c.reclaim([r[-5], r[-4]])
                c.xor(r[-5], s12, v[0])
                c.xor(r[-4], ONE, s11, div[2])  # r[-4] after j=12
                # Replay j=13..17 on [r[-5], r[-4]] keeping h16, h17 + c1_16, c1_17?
                # Even simpler: keep h17, h16 (2 wires) leaving 2 wires for do_j18_f5_mux!
                # Wait: we have 4 free wires (after reclaiming r[-5], r[-4]!).
                # Keeping h17, h16 uses 2 wires -> 2 free wires left for do_j18_f5_mux (needs 2 wires: h18, c1)!
                kept = {}
                for j in range(13, 18):
                    t = 6 - j
                    sj = sig[j]
                    a, b = div[-7 - t : -5 - t]
                    src0, src1 = div[-5 - t], div[-4 - t]
                    for w in (r[-5], r[-4]): c.xor(w, ONE, sj)
                    # compute h_j = a ^ (sj & (b^a))
                    if a == ONE:
                        c.x(b); hj = c.and_compute(sj, b); c.x(b); c.x(hj)
                    else:
                        c.cx(a, b); hj = c.and_compute(sj, b); c.cx(a, b); c.cx(a, hj)
                    # carry out of bit -5 into bit -4: MAJ(src0, r[-5], hj)
                    c.cx(hj, src0); c.cx(hj, r[-5])
                    c.ccx(src0, r[-5], r[-4])
                    c.xor(r[-4], src1, hj)
                    c.cx(hj, r[-5]); c.cx(hj, src0)
                    c.xor(r[-5], src0, hj)
                    for w in (r[-5], r[-4]): c.xor(w, ONE, sj)
                    if j in (16, 17):
                        kept[j] = hj
                    else:
                        if a == ONE:
                            c.x(hj); c.x(b); c.and_erase(sj, b, hj); c.x(b)
                        else:
                            c.cx(a, hj); c.cx(a, b); c.and_erase(sj, b, hj); c.cx(a, b)
                c.z(r[-5], b_rm5); c.z(r[-4], b_rm4)
                do_j18_f5_mux()
                for j in (17, 16, 15, 14):
                    t = 6 - j
                    s = sig[j]
                    win = [r[i] for i in range(-5, 16 - j)]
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
    # D[18] = ~sig[1], D[17..0] = sig[2..19] -> return LSB first: [sig[19], ..., sig[1]]
    return [sig[i] for i in range(19, 0, -1)]


def self_test():
    from screen_front import norm_root_m7_full, div1_lin_m7, _wrap

    def div1_lin_m7_1ms(Q, delta):
        d = 2 * Q + 1; F1 = 5; p_cut = -4
        V = _wrap(delta.astype(np.int64) << F1, 21)
        s = {1: (V < 0).astype(np.int64)}
        for j in range(1, 19):
            t = 6 - j
            if t >= p_cut: p, cin, ext = t, 0, 0
            elif t == p_cut - 1: p, cin, ext = p_cut, 1 - s[j], 0
            elif t == p_cut - 2: p, cin, ext = p_cut, (d >> 1) & 1, 0
            else:
                p = -F1
                idx = (p - 1) - t
                cin = (d >> idx) & 1 if idx >= 0 else 0
                ext = (s[j - 1] ^ (Q & 1)) if (t == p_cut - 3) else 0
            T = (d >> (p - t)) << (p + F1)
            V = _wrap(V + ext - (1 - 2 * s[j]) * (T + (cin << (p + F1))), 21 - j)
            s[j + 1] = (V < 0).astype(np.int64)
        D = (1 - s[1]) << 18
        for j in range(2, 20): D = D + (s[j] << (19 - j))
        return _wrap(D, 19)

    rng = np.random.default_rng(2026)
    xs = np.concatenate([
        np.arange(1, 300, dtype=np.int64),
        rng.integers(1, 3133453, 2000, dtype=np.int64),
    ])
    k, q, dl = norm_root_m7_full(xs)
    v_val = q - 128

    for F1, mode, mu in [(5, "dm1_1ms", 0), (5, "dm1", 0), (5, "mux", 18), (4, "dm1", 0), (4, "mux", 18)]:
        c = Tape(36)
        c.rare = 35
        c.reclaim([22, 23, 24, 25, 35])  # 27 live: delta(0..14), v(15..21), F(22..25), rare(35)
        D_wires = div1_lin(c, list(range(15)), list(range(15, 22)), F1=F1, mode=mode)
        assert len(D_wires) == 19 and c.peak <= 36 and len(c.free) == 5, (len(D_wires), c.peak, len(c.free))
        s = c.summary()
        fwd_t, rev_t = s[0][3], s[0][4]

        # Verify bit-exact against reference AND full forward+reverse roundtrip on 3 random HMR seeds!
        if mode == "dm1_1ms":
            D_ref = div1_lin_m7_1ms(q, dl)
        else:
            _, D_ref, w1 = div1_lin_m7(q, dl, F1=F1, rows=18, mux_upto=mu)
            assert not w1
        undo = c.rev(c.ops)
        for seed in (1, 2, 3):
            sim = K.Sim(len(xs), 36, seed=seed)
            sim.set_word(range(15), dl & ((1 << 15) - 1))
            sim.set_word(range(15, 22), v_val)
            start_q = sim.q.copy()
            sim.run(c.ops)
            D_got = np.zeros(len(xs), dtype=np.int64)
            for bi, w in enumerate(D_wires):
                D_got |= sim.q[w].astype(np.int64) << bi
            D_got = np.where(D_got >= (1 << 18), D_got - (1 << 19), D_got)
            assert np.array_equal(D_got, D_ref), f"F1={F1} {mode} MISMATCH: max={np.max(np.abs(D_got-D_ref))}"
            sim.run(undo)
            assert np.array_equal(sim.q, start_q), f"F1={F1} {mode} state not restored!"
            assert not np.any(sim.sign), f"F1={F1} {mode} residual signs: {np.sum(sim.sign)}"
        print(
            f"VERIFIED DIV1_lin F1={F1} {mode:7s}: peak={c.peak}, fwd={fwd_t:6.2f}, rev={rev_t:6.2f}, "
            f"TOTAL={fwd_t+rev_t:6.2f} T (vs skip 320.50 T -> {fwd_t+rev_t-320.50:+6.2f} T!) [3 seeds x {len(xs)} PASS]",
            flush=True,
        )


if __name__ == "__main__":
    self_test()
