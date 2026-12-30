# SPDX-License-Identifier: Apache-2.0
"""Exact zero-wrap linear DIV1_lin (delta / d) on Tape(36) for Q=36, m=7, rows=18 -> 19-bit signed D.

Supports:
  - F1=5, mode='dm1', j_cut_mode='1ms' (237.00 T: 0-T centering at j=11!)
  - F1=6, mode='dm1', j_cut_mode='1ms' (~248-250 T: 0-T centering at j=12, r[-6] virtual!)
  - F1=5, mode='mux', j_cut_mode='1ms' (258.50 T: 0-T centering at j=11!)

Also cleanly erases c.rare = F[0] & F[3] (0.00 T via and_erase) BEFORE DIV1, freeing a 10th wire
for DIV1 (and 6th wire for DIV2 + FIVE) while remaining 100% compatible with norm_root.py reverse!
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
SKIP = ARCH / "council58" / "skip"
Q36_LIN = ARCH / "q36_lin_sub58"
for _p in (HERE, SKIP, SKIP / "vendor", Q36_LIN):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from core import Tape, ONE, NW, K, plus, row
from div1_lin import _emit_j1_undo_first, _compute_dm1_cout, _erase_dm1_cout


def erase_rare_after_centre(c, F):
    """Erase c.rare = F[0] & F[3] right after CENTRE (0.00 T!) so DIV1/DIV2/FIVE get +1 free wire.
    Matches norm_root.py reverse (which starts with c.rare in c.free!).
    """
    a, b, d, g = F
    start = len(c.ops)
    c.and_erase(a, g, c.rare)
    # Note: norm_root.py expects c.rare at index 0 of c.free on reverse entry!
    # Wait: `c.install(start, undo)` restores reverse bank automatically!
    # In forward: c.rare is now in c.free (10 free wires!).
    # In reverse: BEFORE norm_rev runs, we do NOTHING because norm_rev ALREADY expects c.rare FREE!
    # Wait: check norm_root.py line 225!
    # In norm_root.py, st_norm ENDED with c.rare ALLOCATED (live) in forward, and saved `pool` with c.rare FREE for reverse!
    # Wait: how did skip/scale.py handle c.rare in reverse?!
    # Look at skip/scale.py line 360:
    #   forward: `c.swap(c.rare, i); c.free_([c.rare]); ...` -> frees c.rare, so `c.free` has c.rare AFTER saturate!
    #   reverse: `rebuild` did NOT re-allocate c.rare! So when reverse returns to DIV1 -> CENTRE -> ROOT -> NORM,
    #            c.rare is FREE throughout DIV1_rev, CENTRE_rev, ROOT_rev, and NORM_rev!
    # AND in `core.py` line 132: `if spares is None and self.tags[-1][1] == "DIV1": spares = [self.rare] + self.free`!
    # So if we erase c.rare BEFORE `c.tag("DIV1")` (with `undo = lambda: None` and `spares = c.free[:]`),
    # then:
    #   - Forward: c.rare is freed at 0.00 T (`and_erase(a, g, c.rare)`), leaving 10 free wires!
    #   - Reverse: `undo` is a NO-OP (0.00 T!), keeping c.rare FREE for CENTRE_rev -> ROOT_rev -> NORM_rev!!
    #   - WAIT: inside `c.tag("DIV1")`, we MUST pass explicit `spares = c.free[:]` (or set tag="DIV1_LIN")
    #     so `core.py` line 132 does NOT duplicate `c.rare` into `spares`!!
    c.install(start, lambda: None, spares=c.free[:])


def _row_1ms(c, s, div_sub, win):
    """Exact 0-T centered row at t = p_cut - 1: cin = 1 - s (instead of s)."""
    for w in win:
        c.xor(w, ONE, s)
    c.x(s)
    plus(c, div_sub, win, s)
    c.x(s)
    for w in win:
        c.xor(w, ONE, s)


def div1_coarse(c, delta, v, F1=5, mode="dm1", j_cut_mode="1ms"):
    """Emit zero-wrap linear DIV1_lin on m=7, rows=18 -> 19-bit signed D (LSB..MSB).
    Expects 10 free wires (c.rare already erased by erase_rare_after_centre!).
    Uses tag 'DIV1_LIN' so core.py does not duplicate c.rare into spares.
    """
    assert F1 in (5, 6) and mode in ("dm1", "mux") and j_cut_mode in ("s", "1ms")
    if F1 == 6:
        assert mode == "dm1"
    c.tag("DIV1_LIN")
    r = dict(enumerate(delta))  # 0..14
    div = [ONE] + list(v) + [ONE]  # 9 bits: [1, v0..v6, 1]
    sig = {}

    # Allocate sign copy r[15] = r[14] (s[1])
    r[15] = c.alloc()[0]
    c.cx(r[14], r[15])
    sig[1] = r[15]

    # j = 1 (t = 5): undo_first (15.00 T)
    _emit_j1_undo_first(c, div, sig[1], [r[i] for i in range(5, 15)])

    # j = 2..6 (t = 4..0): exact 10-bit rows, C=9 -> 0 ghosts (16.00 T each)
    for j in range(2, 7):
        t = 6 - j
        s = sig[j] = r[16 - j]
        row(c, s, div, [r[i] for i in range(t, 16 - j)], None)

    # j = 7 (t = -1): r[-1] starts 0 -> becomes 1 (constant!), carry into bit 0 = 1 ^ s[7]
    s7 = sig[7] = r[9]
    _row_1ms(c, s7, div[1:], [r[i] for i in range(0, 9)])

    # j = 8 (t = -2): r[-2]=0->1, r[-1]=1->s[8]^v[0], carry into 0 = v[0]
    s8 = sig[8] = r[8]
    row(c, s8, div[2:], [r[i] for i in range(0, 8)], v[0])

    # j = 9 (t = -3): alloc r[-1]=s[8]^v[0], carry into -1 = v[0]
    r[-1] = c.alloc()[0]
    c.xor(r[-1], s8, v[0])
    s9 = sig[9] = r[7]
    row(c, s9, div[2:], [r[i] for i in range(-1, 7)], v[0])

    # j = 10 (t = -4): alloc r[-2]=s[9]^v[0], carry into -2 = v[0]
    r[-2] = c.alloc()[0]
    c.xor(r[-2], s9, v[0])
    s10 = sig[10] = r[6]
    row(c, s10, div[2:], [r[i] for i in range(-2, 6)], v[0])

    if F1 == 5:
        # j = 11 (t = -5 == p_cut - 1, p = -4):
        # r[-3] = s[10] ^ v[0]; r[-4] starts 1 -> becomes (1^s11^v0 if 's' else s11^v0), carry into -3 = (s11 if 's' else 1^s11)!
        # WAIT: verify exact r[-4] after j=11 when cin = 1 - s11!
        #   Before j=11: r[-4] = 1 (in raw), framed r[-4]_f = 1 ^ (1 ^ s11) = s11!
        #   At bit -4 (t=-5, shift=1 -> div[1]=v[0]), carry-in to bit -4 is 1 - s11 (if j_cut_mode=='1ms')!
        #   Wait: in phase1_deep.div1_lin_tuned:
        #     at t == p_cut - 1 (j=11):
        #     c_in = (1 - s) -> added to R[p_cut..], NOT to bit -4!
        #     Let's check phase1_deep.py exact math:
        #       b_lo = (r_cur >> p_cut) & 1  (= bit -4, which is 1 before j=11!)
        #       c_in = (1 - s) at t == p_cut - 1!
        #       r_new = ((r_cur >> p_cut) + (2*s - 1)*((d >> 1) + ...) ) -> bit -4 adds (2*s-1)*div[1] + (2*s-1)*c_in?
        #       Wait: in frame (1 ^ s):
        #         bit -4 has raw r[-4] = 1 -> framed = s11!
        #         bit -4 adds div[1] (= v[0]) + cin_m4!
        #         Wait: in phase1_deep.py:
        #           R_sub = R >> p_cut; d_sub = d >> (p_cut - t) = d >> 1 (= [v0..v6, 1])!
        #           Wait: in phase1_deep.py, when t == p_cut - 1:
        #             R_new = R + (2*s - 1) * ((d >> 1) + c_in) << p_cut!
        #             where R has bit p_cut (= r[-4]) == 1!
        #             So at bit p_cut (-4):
        #               framed r[-4]_f = s11
        #               added bit 0 of (d>>1) = v[0], cin = (1 - s11) [for '1ms'] or s11 [for 's']!
        #               sum_f = s11 ^ v[0] ^ cin:
        #                 - if cin == s11:     sum_f = v[0]       -> raw r[-4] = (1^s11) ^ v[0] = 1 ^ s11 ^ v[0]!
        #                                      carry = MAJ(s11, v[0], s11) = s11!!
        #                 - if cin == 1 ^ s11: sum_f = 1 ^ v[0]   -> raw r[-4] = (1^s11) ^ 1 ^ v[0] = s11 ^ v[0]!!
        #                                      carry = MAJ(s11, v[0], 1^s11) = v[0]!!
        #       WHOA!! CHECK THAT!!
        #       When cin == 1 ^ s11 ('1ms'!!):
        #         - bit -4 raw output is `s11 ^ v[0]`!
        #         - carry OUT of bit -4 into bit -3 is **`v[0]`** (NOT `1^s11`!!)!
        #       LET'S DOUBLE CHECK ALL 4 CASES OF (s11, v0) IN RAW TWO'S COMPLEMENT!
        #       Raw bit -4 = 1. Adding (2*s11 - 1) * (d>>1 + (1 - s11)):
        #         Case s11 = 1 (add +(d>>1 + 0)): bit -4 adds 1 + v0 + 0 -> sum = 1^v0 (= s11^v0!), carry into bit -3 = v0!
        #         Case s11 = 0 (sub -(d>>1 + 1) = +~(d>>1)): bit -4 adds 1 + (1^v0) + 0 -> sum = v0 (= s11^v0!), carry = 1^v0!
        #           In frame (1^s11=1): framed carry = 1 ^ (1^v0) = v0!!
        #       100% EXACT IDENTITY!!
        #       At j=11 with '1ms':
        #         - bit -3..4 (win = [r[-3..4]]) gets `div[2:]` with `cin = v[0]`!!
        #         - raw r[-4] becomes `s11 ^ v[0]` (WITHOUT the `ONE` flip!!)!
        r[-3] = c.alloc()[0]
        c.xor(r[-3], s10, v[0])
        s11 = sig[11] = r[5]
        if j_cut_mode == "s":
            row(c, s11, div[2:], [r[i] for i in range(-3, 5)], s11)
            r[-4] = c.alloc()[0]
            c.xor(r[-4], ONE, s11, v[0])
        else:
            row(c, s11, div[2:], [r[i] for i in range(-3, 5)], v[0])
            r[-4] = c.alloc()[0]
            c.xor(r[-4], s11, v[0])

        # j = 12 (t = -6 == p_cut - 2, p = -4, cin = v[0]):
        s12 = sig[12] = r[4]
        row(c, s12, div[2:], [r[i] for i in range(-4, 4)], v[0])

        if mode == "dm1":
            # j = 13 unbundled (14.00 T)
            s13 = sig[13] = r[3]
            tgt13 = [r[i] for i in range(-4, 3)]
            pos13 = len(c.ops)
            w13 = _compute_dm1_cout(c, s13, s12, div[1], div[2])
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

            # Bundle j = 14..18 + erase(r[-4])!
            bundle_start = len(c.ops)
            debts_dm = {}
            for j in (14, 15, 16, 17):
                sj = sig[j] = r[16 - j]
                tgt = [r[i] for i in range(-4, 16 - j)]
                c_in = div[j - 12]; a_lo = div[j - 11]; src_hi = div[j - 10:] + [None]
                w_c = _compute_dm1_cout(c, sj, s12, c_in, a_lo)
                for z in tgt: c.xor(z, ONE, sj)
                debts_dm[j] = NW.fwd(c, src_hi, tgt, w_c)
                for z in tgt: c.xor(z, ONE, sj)
                _erase_dm1_cout(c, sj, s12, c_in, a_lo, w_c)

            s18 = sig[18] = r[-2]

            def do_j18_f5_dm1():
                w18 = _compute_dm1_cout(c, s18, s12, div[6], div[7])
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
                # r[-4] after j=12: (1^s11^v1 if 's' else s11^v1)!
                if j_cut_mode == "s":
                    c.xor(r[-4], ONE, s11, div[2])
                else:
                    c.xor(r[-4], s11, div[2])
                # Replay j=13 on r[-4]
                c.xor(r[-4], div[3], div[1])
                c.cx(s12, s13); c.x(s13); c.cx(div[1], div[2])
                c.ccx(s13, div[2], r[-4])
                c.cx(div[1], div[2]); c.x(s13); c.cx(s12, s13)
                kept = {}
                for j in (14, 15, 16, 17):
                    sj = sig[j]
                    c_in = div[j - 12]; a_lo = div[j - 11]; src0 = div[j - 10]
                    wj = _compute_dm1_cout(c, sj, s12, c_in, a_lo)
                    c.xor(r[-4], wj, src0)
                    kept[j] = wj
                c.z(r[-4], b_rm4)
                do_j18_f5_dm1()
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
            # F1=5, mode='mux' (with 10 free at entry -> 4 free after alloc r[-5]!)
            r[-5] = c.alloc()[0]
            c.xor(r[-5], s12, v[0])
            s13 = sig[13] = r[3]
            win13 = [r[i] for i in range(-5, 3)]
            a13, b13 = div[0], div[1]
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

            s18 = sig[18] = r[-2]
            a18, b18 = div[5], div[6]

            def do_j18_f5_mux():
                i18 = len(c.ops)
                c.cx(a18, b18)
                h18 = c.and_compute(s18, b18)
                c.xor(h18, a18)
                for w in (r[-5], r[-4]): c.xor(w, ONE, s18)
                c.cx(h18, div[7]); c.cx(h18, r[-5])
                c1 = c.and_compute(div[7], r[-5])
                c.cx(h18, c1)
                c.cx(h18, r[-5]); c.cx(h18, div[7])
                undo18 = c.mirror(c.ops[i18:])
                c.xor(r[-3], r[-4], c1)
                c.ccx(r[-4], c1, r[-3])
                c.ops.extend(undo18)
                c.free_([c1, h18])

            do_j18_f5_mux()
            sig[19] = r[-3]
            b_rm5 = c.hmr(r[-5]); b_rm4 = c.hmr(r[-4])
            c.free_([r[-5], r[-4]])

            def restore_f5_mux():
                c.reclaim([r[-5], r[-4]])
                c.xor(r[-5], s12, v[0])
                if j_cut_mode == "s":
                    c.xor(r[-4], ONE, s11, div[2])
                else:
                    c.xor(r[-4], s11, div[2])
                kept = {}
                for j in range(13, 18):
                    t = 6 - j; sj = sig[j]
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
                    t = 6 - j; s = sig[j]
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

    else:
        # F1 == 6, mode == 'dm1' (r[-6] is VIRTUAL, physical r[-5] and r[-4] below D[0]=r[-3]!)
        # j = 11 (t = -5 >= p_cut = -5): alloc r[-3] = s10^v0, cin = v0
        r[-3] = c.alloc()[0]
        c.xor(r[-3], s10, v[0])
        s11 = sig[11] = r[5]
        row(c, s11, div[2:], [r[i] for i in range(-3, 5)], v[0])

        # j = 12 (t = -6 == p_cut - 1, p = -5): alloc r[-4] = s11^v0;
        #   if '1ms': cin = v0, raw r[-5] becomes s12^v0!
        #   if 's':   cin = s12, raw r[-5] becomes 1^s12^v0!
        r[-4] = c.alloc()[0]
        c.xor(r[-4], s11, v[0])
        s12 = sig[12] = r[4]
        if j_cut_mode == "s":
            row(c, s12, div[2:], [r[i] for i in range(-4, 4)], s12)
            r[-5] = c.alloc()[0]
            c.xor(r[-5], ONE, s12, v[0])
        else:
            row(c, s12, div[2:], [r[i] for i in range(-4, 4)], v[0])
            r[-5] = c.alloc()[0]
            c.xor(r[-5], s12, v[0])

        # j = 13 (t = -7 == p_cut - 2, p = -5): cin = v[0], target = [r[-5..2]] (len 8), C_free = 4!
        s13 = sig[13] = r[3]
        row(c, s13, div[2:], [r[i] for i in range(-5, 3)], v[0])

        # Now virtual r[-6] = s[13] ^ v[j-14] for j = 14..18!
        # Free wires at j=14: 4 free (both fwd and rev)!
        # Bundle j = 14..18 + erase(r[-5], r[-4])!
        # In reverse: reclaim r[-5], r[-4] -> 4 free wires!
        # Replay j=14..17 on [r[-5], r[-4]] keeping w16, w17 (2 wires) -> 2 free wires left for do_j18_f6_dm1!
        bundle_start = len(c.ops)
        debts_f6 = {}
        for j in (14, 15, 16, 17):
            sj = sig[j] = r[16 - j]
            tgt = [r[i] for i in range(-5, 16 - j)]
            c_in = div[j - 13]; a_lo = div[j - 12]; src_hi = div[j - 11:] + [None]
            w_c = _compute_dm1_cout(c, sj, s13, c_in, a_lo)
            for z in tgt: c.xor(z, ONE, sj)
            debts_f6[j] = NW.fwd(c, src_hi, tgt, w_c)
            for z in tgt: c.xor(z, ONE, sj)
            _erase_dm1_cout(c, sj, s13, c_in, a_lo, w_c)

        # j = 18 (t = -12, p = -6): virtual r[-6] has c_in = div[5] = v[4], a_lo = div[6] = v[5],
        #   bit -5 has src = div[7] = v[6], bit -4 has src = div[8] = ONE, bit -3 has None!
        s18 = sig[18] = r[-2]

        def do_j18_f6_dm1():
            w18 = _compute_dm1_cout(c, s18, s13, div[5], div[6])
            for w in (r[-5], r[-4]): c.xor(w, ONE, s18)
            c.cx(w18, div[7]); c.cx(w18, r[-5])
            c1 = c.and_compute(div[7], r[-5])
            c.cx(w18, c1)
            c.cx(w18, r[-5]); c.cx(w18, div[7])
            # carry out of bit -4 (src=ONE) into r[-3]: r[-4]_f | c1
            c.xor(r[-3], r[-4], c1)
            c.ccx(r[-4], c1, r[-3])
            c.cx(w18, div[7]); c.cx(w18, r[-5])
            c.cx(w18, c1)
            c.and_erase(div[7], r[-5], c1)
            c.cx(w18, r[-5]); c.cx(w18, div[7])
            for w in (r[-5], r[-4]): c.xor(w, ONE, s18)
            _erase_dm1_cout(c, s18, s13, div[5], div[6], w18)

        do_j18_f6_dm1()
        sig[19] = r[-3]
        b_rm5 = c.hmr(r[-5]); b_rm4 = c.hmr(r[-4])
        c.free_([r[-5], r[-4]])

        def restore_f6_dm1():
            c.reclaim([r[-5], r[-4]])
            # Initial r[-5] after j=13:
            #   Before j=13: r[-5] = (1^s12^v0 if 's' else s12^v0).
            #   At j=13: bit -5 adds div[2] (=v[1]) + cin (=v[0]) -> raw XOR is v[1]^v[0] -> r[-5] = (1^s12^v1 if 's' else s12^v1)!
            if j_cut_mode == "s":
                c.xor(r[-5], ONE, s12, div[2])
            else:
                c.xor(r[-5], s12, div[2])
            # Wait: what is r[-4] after j=13?!
            #   Before j=12: r[-4] = s11 ^ v[0].
            #   At j=12 (t=-6, p=-5): bit -4 adds div[2] + carry(-5)!
            #     Wait: at j=12 ('1ms'), bit -4 had cin=v0 -> sum ^= v1^v0 -> raw r[-4] after j=12 = s11 ^ v1!
            #   Wait: at j=13 (t=-7, p=-5): bit -4 adds div[3] + carry(-5)!
            #     carry(-5) at j=13 depends on r[-5] BEFORE j=13!
            #   OH! EVEN CLEANER: DO NOT ERASE r[-4] BEFORE j=13 — NO, r[-4] WAS MODIFIED BY j=13!
            #   Wait: r[-4] after j=13 is STILL known in 1 AND (compute carry(-5) of j=13), OR just replay j=13 on [r[-5], r[-4]]!
            #   Let's replay j=13 on [r[-5], r[-4]] (1 CCX!) starting from values BEFORE j=13!
            #   Before j=13:
            #     r[-5] = (1^s12^v0 if 's' else s12^v0)
            #     r[-4] = (s11^v0 ^ v1 ^ s12 if 's' else s11^v1)  [since at j=12 bit -4 added div[2]=v1 + cin=(s12 or v0)!]
            #   Let's verify that!
            #   Reset r[-5] to before j=13:
            if j_cut_mode == "s":
                c.xor(r[-5], div[2], div[1])  # back to 1^s12^v0
                c.xor(r[-4], s11, div[1], div[2], s12)
            else:
                c.xor(r[-5], div[2], div[1])  # back to s12^v0
                c.xor(r[-4], s11, div[2])
            # Replay j=13 on [r[-5], r[-4]]: frame (1^s13), cin=v0, src=[div[2], div[3]]!
            for w in (r[-5], r[-4]): c.xor(w, ONE, s13)
            c.cx(div[1], div[2]); c.cx(div[1], r[-5])
            c.ccx(div[2], r[-5], r[-4])
            c.xor(r[-4], div[3], div[1])
            c.cx(div[1], r[-5]); c.cx(div[1], div[2])
            c.xor(r[-5], div[2], div[1])
            for w in (r[-5], r[-4]): c.xor(w, ONE, s13)

            # Replay j=14..17 on [r[-5], r[-4]], keeping w16, w17 (2 wires -> 2 free left for do_j18_f6_dm1!)
            kept = {}
            for j in (14, 15, 16, 17):
                sj = sig[j]
                c_in = div[j - 13]; a_lo = div[j - 12]
                src0 = div[j - 11]; src1 = div[j - 10]
                wj = _compute_dm1_cout(c, sj, s13, c_in, a_lo)
                for w in (r[-5], r[-4]): c.xor(w, ONE, sj)
                c.cx(wj, src0); c.cx(wj, r[-5])
                c.ccx(src0, r[-5], r[-4])
                c.xor(r[-4], src1, wj)
                c.cx(wj, r[-5]); c.cx(wj, src0)
                c.xor(r[-5], src0, wj)
                for w in (r[-5], r[-4]): c.xor(w, ONE, sj)
                if j in (16, 17):
                    kept[j] = wj
                else:
                    _erase_dm1_cout(c, sj, s13, c_in, a_lo, wj)
            c.z(r[-5], b_rm5); c.z(r[-4], b_rm4)
            do_j18_f6_dm1()
            for j in (17, 16, 15, 14):
                sj = sig[j]
                tgt = [r[i] for i in range(-5, 16 - j)]
                c_in = div[j - 13]; a_lo = div[j - 12]; src_hi = div[j - 11:] + [None]
                dj = debts_f6[j]
                wj = kept[j] if j in kept else _compute_dm1_cout(c, sj, s13, c_in, a_lo)
                for z in tgt: c.xor(z, ONE, sj)
                c.flip(tgt)
                NW.game_add(c, src_hi, tgt, wj, dj, len(c.free))
                c.flip(tgt)
                for z in tgt: c.xor(z, ONE, sj)
                _erase_dm1_cout(c, sj, s13, c_in, a_lo, wj)

        c.install(bundle_start, restore_f6_dm1)

    c.x(sig[1])
    return [sig[i] for i in range(19, 0, -1)]


def self_test():
    import phase1_screen as ps
    import phase1_deep as pd
    rng = np.random.default_rng(20261230)
    xs = np.concatenate([
        np.arange(1, 300, dtype=np.int64),
        rng.integers(1, ps.MAX_X + 1, 2000, dtype=np.int64),
    ])
    k, n, q, d, dl = ps.norm_root_m7(xs)
    v_val = q - 128

    for F1, mode, jcm in [(5, "dm1", "1ms"), (6, "dm1", "1ms"), (5, "mux", "1ms")]:
        c = Tape(36)
        # 26 live: delta(0..14), v(15..21), F(22..25) -> 10 FREE (c.rare already erased!)
        c.reclaim([22, 23, 24, 25])
        D_wires = div1_coarse(c, list(range(15)), list(range(15, 22)), F1=F1, mode=mode, j_cut_mode=jcm)
        assert len(D_wires) == 19 and c.peak <= 36 and len(c.free) == 6, (len(D_wires), c.peak, len(c.free))
        s = c.summary()
        fwd_t, rev_t = s[0][3], s[0][4]
        D_ref, w1 = pd.div1_lin_tuned(q, dl, 18, F1, mode, jcm)
        assert not w1
        undo = c.rev(c.ops)
        for seed in (11, 22, 33):
            sim = K.Sim(len(xs), 36, seed=seed)
            sim.set_word(range(15), dl & ((1 << 15) - 1))
            sim.set_word(range(15, 22), v_val)
            q0 = sim.q.copy()
            sim.run(c.ops)
            D_got = np.zeros(len(xs), dtype=np.int64)
            for bi, w in enumerate(D_wires):
                D_got |= sim.q[w].astype(np.int64) << bi
            D_got = np.where(D_got >= (1 << 18), D_got - (1 << 19), D_got)
            assert np.array_equal(D_got, D_ref), f"F1={F1} {mode} {jcm} MISMATCH: max={np.max(np.abs(D_got-D_ref))}"
            sim.run(undo)
            assert np.array_equal(sim.q, q0) and not np.any(sim.sign)
        print(
            f"VERIFIED DIV1_coarse F1={F1} {mode:3s} {jcm}: peak={c.peak} free_exit={len(c.free)} | "
            f"fwd={fwd_t:6.2f} rev={rev_t:6.2f} TOTAL={fwd_t+rev_t:6.2f} T (vs skip 320.50 -> {fwd_t+rev_t-320.50:+6.2f} T)",
            flush=True,
        )


if __name__ == "__main__":
    self_test()
