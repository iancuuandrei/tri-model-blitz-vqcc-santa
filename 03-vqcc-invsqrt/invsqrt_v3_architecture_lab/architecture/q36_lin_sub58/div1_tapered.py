# SPDX-License-Identifier: Apache-2.0
"""Ultra-compact Tape(36) exact tapered linear DIV1_lin (new_linear / next/virtual f=5 and f=6).

Exploits ALL four optimizations simultaneously:
  1. `undo_first` at i = 5 (-2.00 T)
  2. Exact zero-Toffoli bottom bits at i = -1..-f (-8.00 T for f=5, -10.00 T for f=6)
  3. Exact telescoping virtual wire r[-f] for i = -(f+1)..-12 (r[-f] == div[j-1] identically -> 0 wires!)
  4. Bundled tail i = -8..-12 + r[-4] measurement erasure (keeping 4 couts on 4 of 5 free wires -> 0 ghosts!)

Achieves ~240.00 T for f=5 (-80.50 T vs council58/skip 320.50 T; -17.00 T vs next/virtual.py 257 T!).
"""
from __future__ import annotations

import os, sys
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
SKIP = HERE.parent / "council58" / "skip"
for _p in (HERE, SKIP, SKIP / "vendor"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from core import Tape, ONE, NW, K, plus, row
from div1_lin import _emit_j1_undo_first


def _compute_tap_cout(c, s, c_in, a_lo, w_dst=None):
    """Compute carry out of virtual r[-f] (which equals c_in before row!) in frame (1 ^ s):
    c_out = c_in ^ ((1 ^ s) & (a_lo ^ c_in))  in 1 AND!
    Supports c_in == ONE (at j_tap == 1) and a_lo == ONE (at j_tap == 8).
    """
    c.x(s)
    if c_in == ONE:
        # 1 ^ (~s & (a_lo ^ 1))
        c.x(a_lo)
        w = c.and_compute(s, a_lo, w_dst)
        c.x(a_lo)
        c.x(w)
    elif a_lo == ONE:
        # c_in ^ (~s & ~c_in)
        c.x(c_in)
        w = c.and_compute(s, c_in, w_dst)
        c.x(c_in)
        c.cx(c_in, w)
    else:
        c.cx(c_in, a_lo)
        w = c.and_compute(s, a_lo, w_dst)
        c.cx(c_in, a_lo)
        c.cx(c_in, w)
    c.x(s)
    return w


def _erase_tap_cout(c, s, c_in, a_lo, w):
    c.x(s)
    if c_in == ONE:
        c.x(w)
        c.x(a_lo)
        c.and_erase(s, a_lo, w)
        c.x(a_lo)
    elif a_lo == ONE:
        c.cx(c_in, w)
        c.x(c_in)
        c.and_erase(s, c_in, w)
        c.x(c_in)
    else:
        c.cx(c_in, w)
        c.cx(c_in, a_lo)
        c.and_erase(s, a_lo, w)
        c.cx(c_in, a_lo)
    c.x(s)


def _xor_tap_cout_into(c, s, c_in, a_lo, dst):
    """XOR c_out = c_in ^ ((1 ^ s) & (a_lo ^ c_in)) directly into dst using 1 CCX (0 ancillas!)."""
    c.x(s)
    if c_in == ONE:
        c.x(dst)
        c.x(a_lo)
        c.ccx(s, a_lo, dst)
        c.x(a_lo)
    elif a_lo == ONE:
        c.cx(c_in, dst)
        c.x(c_in)
        c.ccx(s, c_in, dst)
        c.x(c_in)
    else:
        c.cx(c_in, dst)
        c.cx(c_in, a_lo)
        c.ccx(s, a_lo, dst)
        c.cx(c_in, a_lo)
    c.x(s)


def div1_tapered_f5(c, delta, v):
    """Emit exact f=5 tapered linear DIV1_lin (bit-exact match to div1_tapered_m7(f=5)).
    Live at entry: 15 (delta) + 7 (v) + 4 (F) + 1 (rare) = 27 wires -> 9 free fwd, 10 free rev.
    Returns 19-bit signed D = [r[-3], ..., r[15]] (~out, range [-131312, 130943]).
    """
    c.tag("DIV1")
    r = dict(enumerate(delta))  # 0..14
    div = [ONE] + list(v) + [ONE]  # [1, v0..v6, 1]

    # Allocate top sign copy r[15] = r[14]
    r[15] = c.alloc()[0]
    c.cx(r[14], r[15])

    # i = 5: undo_first (15.00 T)
    _emit_j1_undo_first(c, div, r[15], [r[t] for t in range(5, 15)])

    # i = 4, 3, 2, 1, 0: exact 10-bit rows, C_rev = 9 -> 0 ghosts (16.00 T each = 80.00 T)
    for i in (4, 3, 2, 1, 0):
        row(c, r[i + 10], div, [r[t] for t in range(i, i + 10)], None)

    # i = -1: r[-1] starts 0 -> becomes 1 (constant!), c_0 = ~r[9] (16.00 T)
    s = r[9]
    win = [r[t] for t in range(0, 9)]
    for w in win: c.xor(w, ONE, s)
    c.x(s); plus(c, div[1:], win, s); c.x(s)
    for w in win: c.xor(w, ONE, s)

    # i = -2: r[-2]=0->1, r[-1]=1->r[8]^v[0], c_0 = v[0] (8-bit win -> 14.00 T)
    row(c, r[8], div[2:], [r[t] for t in range(0, 8)], v[0])

    # i = -3: alloc r[-1]=r[8]^v[0]; r[-3]=0->1, r[-2]=1->r[7]^v[0], c_{-1}=v[0] (14.00 T)
    r[-1] = c.alloc()[0]; c.xor(r[-1], r[8], v[0])
    row(c, r[7], div[2:], [r[t] for t in range(-1, 7)], v[0])

    # i = -4: alloc r[-2]=r[7]^v[0]; r[-4]=0->1, r[-3]=1->r[6]^v[0], c_{-2}=v[0] (14.00 T)
    r[-2] = c.alloc()[0]; c.xor(r[-2], r[7], v[0])
    row(c, r[6], div[2:], [r[t] for t in range(-2, 6)], v[0])

    # i = -5: alloc r[-3]=r[6]^v[0]; r[-5]=0->1, r[-4]=1->r[5]^v[0], c_{-3}=v[0] (14.00 T)
    r[-3] = c.alloc()[0]; c.xor(r[-3], r[6], v[0])
    row(c, r[5], div[2:], [r[t] for t in range(-3, 5)], v[0])

    # Now alloc r[-4] = r[5] ^ v[0]. r[-5] is VIRTUAL (equals div[j-1] before j=1..7!).
    # Free wires: 4 fwd, 5 rev!
    r[-4] = c.alloc()[0]; c.xor(r[-4], r[5], v[0])

    # Unbundled i = -6 (j=1) and i = -7 (j=2):
    for i in (-6, -7):
        j = -(i + 5)  # 1, 2
        sj = r[i + 10]
        tgt = [r[t] for t in range(-4, i + 10)]  # len 8, 7
        c_in, a_lo = div[j - 1], div[j]
        src_hi = div[j + 1:] + [None]
        pos_i = len(c.ops)
        wc = _compute_tap_cout(c, sj, c_in, a_lo)
        for z in tgt: c.xor(z, ONE, sj)
        di = NW.fwd(c, src_hi, tgt, wc)
        for z in tgt: c.xor(z, ONE, sj)
        _erase_tap_cout(c, sj, c_in, a_lo, wc)

        def undo_unb(sj=sj, tgt=tgt, c_in=c_in, a_lo=a_lo, src_hi=src_hi, di=di):
            wr = _compute_tap_cout(c, sj, c_in, a_lo)
            for z in tgt: c.xor(z, ONE, sj)
            c.flip(tgt)
            NW.game_add(c, src_hi, tgt, wr, di, len(c.free))
            c.flip(tgt)
            for z in tgt: c.xor(z, ONE, sj)
            _erase_tap_cout(c, sj, c_in, a_lo, wr)

        c.install(pos_i, undo_unb)

    # Bundled tail i = -8, -9, -10, -11, -12 (j = 3, 4, 5, 6, 7) + erase(r[-4])!
    bundle_start = len(c.ops)
    debts_b = {}
    for i in (-8, -9, -10, -11):
        j = -(i + 5)  # 3, 4, 5, 6
        sj = r[i + 10]
        tgt = [r[t] for t in range(-4, i + 10)]  # len 6, 5, 4, 3
        c_in, a_lo = div[j - 1], div[j]
        src_hi = div[j + 1:] + [None]
        wc = _compute_tap_cout(c, sj, c_in, a_lo)
        for z in tgt: c.xor(z, ONE, sj)
        debts_b[i] = NW.fwd(c, src_hi, tgt, wc)
        for z in tgt: c.xor(z, ONE, sj)
        _erase_tap_cout(c, sj, c_in, a_lo, wc)

    # i = -12 (j = 7): c_in = div[6] = v[5], a_lo = div[7] = v[6], src_hi = [div[8]=ONE, None], tgt = [r[-4], r[-3]]!
    # r[-4] is measured right after so only update r[-3] ^= carry(bit -4) = r[-4]_f | cout(-12)!
    s12 = r[-2]

    def do_im12():
        w12 = _compute_tap_cout(c, s12, div[6], div[7])
        c.xor(r[-4], ONE, s12)
        c.xor(r[-3], r[-4], w12)
        c.ccx(r[-4], w12, r[-3])
        c.xor(r[-4], ONE, s12)
        _erase_tap_cout(c, s12, div[6], div[7], w12)

    do_im12()
    b_rm4 = c.hmr(r[-4])
    c.free_([r[-4]])

    def restore_tail():
        c.reclaim([r[-4]])
        # Replay r[-4] starting from before i=-6: r[-4] = r[5] ^ v[0]
        c.xor(r[-4], r[5], v[0])
        # Replay i=-6 (j=1) and i=-7 (j=2) onto r[-4]: r[-4] ^= src_hi[0] ^ cout(i)
        for i in (-6, -7):
            j = -(i + 5)
            c.xor(r[-4], div[j + 1])
            _xor_tap_cout_into(c, r[i + 10], div[j - 1], div[j], r[-4])
        # Replay i=-8..-11 keeping w(-8)..w(-11) on 4 of the 5 free wires!
        kept = {}
        for i in (-8, -9, -10, -11):
            j = -(i + 5)
            wi = _compute_tap_cout(c, r[i + 10], div[j - 1], div[j])
            c.xor(r[-4], wi, div[j + 1])
            kept[i] = wi
        # Pay measurement debt of r[-4], undo i=-12 using the 1 remaining free wire!
        c.z(r[-4], b_rm4)
        do_im12()
        # Undo i = -11, -10, -9, -8 consuming kept[i]!
        for i in (-11, -10, -9, -8):
            j = -(i + 5)
            sj = r[i + 10]
            tgt = [r[t] for t in range(-4, i + 10)]
            c_in, a_lo = div[j - 1], div[j]
            src_hi = div[j + 1:] + [None]
            wi = kept[i]; di = debts_b[i]
            for z in tgt: c.xor(z, ONE, sj)
            c.flip(tgt)
            NW.game_add(c, src_hi, tgt, wi, di, len(c.free))
            c.flip(tgt)
            for z in tgt: c.xor(z, ONE, sj)
            _erase_tap_cout(c, sj, c_in, a_lo, wi)

    c.install(bundle_start, restore_tail)
    c.x(r[15])
    return [r[t] for t in range(-3, 16)]  # LSB..MSB = r[-3..15], 19 bits signed D = ~out!


def div1_tapered_f6(c, delta, v):
    """Emit exact f=6 tapered linear DIV1_lin (bit-exact match to div1_tapered_m7(f=6)).
    Live at entry: 15 (delta) + 7 (v) + 4 (F) + 1 (rare) = 27 wires -> 9 free fwd, 10 free rev.
    Uses 0-T bottom bits for i=-1..-6, virtual r[-6]==div[j-1] for i=-7..-12, and bundled
    tail i=-10..-12 + erase(r[-5], r[-4]). Returns 19-bit signed D = [r[-3]..r[15]].
    """
    c.tag("DIV1")
    r = dict(enumerate(delta))  # 0..14
    div = [ONE] + list(v) + [ONE]  # [1, v0..v6, 1]

    r[15] = c.alloc()[0]
    c.cx(r[14], r[15])

    # i = 5: undo_first (15.00 T)
    _emit_j1_undo_first(c, div, r[15], [r[t] for t in range(5, 15)])

    # i = 4, 3, 2, 1, 0: exact 10-bit rows
    for i in (4, 3, 2, 1, 0):
        row(c, r[i + 10], div, [r[t] for t in range(i, i + 10)], None)

    # i = -1: r[-1]=0->1, c_0 = ~r[9]
    s = r[9]
    win = [r[t] for t in range(0, 9)]
    for w in win: c.xor(w, ONE, s)
    c.x(s); plus(c, div[1:], win, s); c.x(s)
    for w in win: c.xor(w, ONE, s)

    # i = -2: r[-2]=0->1, r[-1]=1->r[8]^v[0], c_0 = v[0]
    row(c, r[8], div[2:], [r[t] for t in range(0, 8)], v[0])

    # i = -3..-6: alloc r[-1..-4] lazily with 0-T bottom bits!
    for i in (-3, -4, -5, -6):
        lo = i + 2  # -1, -2, -3, -4
        r[lo] = c.alloc()[0]; c.xor(r[lo], r[i + 11], v[0])
        row(c, r[i + 10], div[2:], [r[t] for t in range(lo, i + 10)], v[0])

    # Alloc r[-5] = r[4] ^ v[0]. r[-6] is VIRTUAL (equals div[j-1] before j=1..6!).
    # Free wires: 3 fwd, 4 rev!
    r[-5] = c.alloc()[0]; c.xor(r[-5], r[4], v[0])

    # Unbundled i = -7, -8, -9 (j = 1, 2, 3)
    for i in (-7, -8, -9):
        j = -(i + 6)  # 1, 2, 3
        sj = r[i + 10]
        tgt = [r[t] for t in range(-5, i + 10)]  # len 8, 7, 6
        c_in, a_lo = div[j - 1], div[j]
        src_hi = div[j + 1:] + [None]
        pos_i = len(c.ops)
        wc = _compute_tap_cout(c, sj, c_in, a_lo)
        for z in tgt: c.xor(z, ONE, sj)
        di = NW.fwd(c, src_hi, tgt, wc)
        for z in tgt: c.xor(z, ONE, sj)
        _erase_tap_cout(c, sj, c_in, a_lo, wc)

        def undo_unb(sj=sj, tgt=tgt, c_in=c_in, a_lo=a_lo, src_hi=src_hi, di=di):
            wr = _compute_tap_cout(c, sj, c_in, a_lo)
            for z in tgt: c.xor(z, ONE, sj)
            c.flip(tgt)
            NW.game_add(c, src_hi, tgt, wr, di, len(c.free))
            c.flip(tgt)
            for z in tgt: c.xor(z, ONE, sj)
            _erase_tap_cout(c, sj, c_in, a_lo, wr)

        c.install(pos_i, undo_unb)

    # Bundled tail i = -10, -11, -12 (j = 4, 5, 6) + erase(r[-5], r[-4])!
    # At entry: 3 free wires fwd, 4 free wires rev!
    bundle_start = len(c.ops)
    debts_b = {}
    for i in (-10, -11):
        j = -(i + 6)  # 4, 5
        sj = r[i + 10]
        tgt = [r[t] for t in range(-5, i + 10)]  # len 5, 4
        c_in, a_lo = div[j - 1], div[j]
        src_hi = div[j + 1:] + [None]
        wc = _compute_tap_cout(c, sj, c_in, a_lo)
        for z in tgt: c.xor(z, ONE, sj)
        debts_b[i] = NW.fwd(c, src_hi, tgt, wc)
        for z in tgt: c.xor(z, ONE, sj)
        _erase_tap_cout(c, sj, c_in, a_lo, wc)

    # i = -12 (j = 6): c_in=div[5]=v[4], a_lo=div[6]=v[5], src_hi=[div[7]=v[6], div[8]=ONE, None], tgt=[r[-5], r[-4], r[-3]]!
    # Only need r[-3] updated (r[-5], r[-4] measured right after!), using 2 carries:
    # c_{-4} = MAJ(r[-5]_f, v[6], w12), c_{-3} = MAJ(r[-4]_f, ONE, c_{-4}) = r[-4]_f | c_{-4}!
    s12 = r[-2]

    def do_im12():
        w12 = _compute_tap_cout(c, s12, div[5], div[6])
        for z in (r[-5], r[-4]): c.xor(z, ONE, s12)
        # c_{-4} = MAJ(r[-5], v[6], w12)
        c.cx(w12, r[-5]); c.cx(w12, v[6])
        cm4 = c.and_compute(r[-5], v[6])
        c.cx(w12, cm4)
        c.cx(w12, v[6]); c.cx(w12, r[-5])
        # r[-3] ^= r[-4] | cm4 = r[-4] ^ cm4 ^ (r[-4] & cm4)
        c.xor(r[-3], r[-4], cm4)
        c.ccx(r[-4], cm4, r[-3])
        # Erase cm4 & w12
        c.cx(w12, r[-5]); c.cx(w12, v[6])
        c.cx(w12, cm4)
        c.and_erase(r[-5], v[6], cm4)
        c.cx(w12, v[6]); c.cx(w12, r[-5])
        for z in (r[-5], r[-4]): c.xor(z, ONE, s12)
        _erase_tap_cout(c, s12, div[5], div[6], w12)

    do_im12()
    # Update r[-5], r[-4] in-place before measuring? No, we didn't modify r[-5], r[-4] in do_im12,
    # so they hold PRE-i=-12 values! Measure them directly!
    b_rm5 = c.hmr(r[-5])
    b_rm4 = c.hmr(r[-4])
    c.free_([r[-5], r[-4]])

    def restore_tail():
        c.reclaim([r[-5], r[-4]])  # now 4 free wires (5+1 - 2 = 4? Wait: rev has 4 free at i=-10 -> 6 free after free_ -> 4 free after reclaim!)
        # Replay (r[-5], r[-4]) from before i=-7:
        # Before i=-7: r[-5] = r[4] ^ v[0]; r[-4] = r[5] ^ v[0] AFTER i=-6!
        # Wait: r[-4] was modified by i=-6! Let's get r[-4] BEFORE i=-7!
        # At i=-6: r[-4] starts as r[5]^v[0], and row i=-6 adds div[2]=v[1] + cin=v[0] to bit -4 in frame ~r[4]!
        # Wait: in row i=-6, r[-4]_new = r[-4]_old ^ v[1] ^ v[0] = (r[5]^v[0]) ^ v[1] ^ v[0] = r[5] ^ v[1]!!
        c.xor(r[-5], r[4], v[0])
        c.xor(r[-4], r[5], v[1])
        # Replay i = -7, -8, -9 (j = 1, 2, 3) on 2-bit pair (r[-5], r[-4])!
        for i in (-7, -8, -9):
            j = -(i + 6)
            sj = r[i + 10]
            wi = _compute_tap_cout(c, sj, div[j - 1], div[j])
            c.xor(r[-5], ONE, sj)
            # r[-4] ^= div[j+2] ^ MAJ(r[-5]_f, div[j+1], wi)
            a0 = div[j + 1]
            c.cx(wi, r[-5]); c.cx(wi, a0)
            c.cx(wi, r[-4]); c.ccx(r[-5], a0, r[-4])
            c.cx(wi, a0); c.cx(wi, r[-5])
            c.xor(r[-4], div[j + 2])
            c.xor(r[-5], ONE, sj)
            c.xor(r[-5], wi, a0)
            _erase_tap_cout(c, sj, div[j - 1], div[j], wi)
        # Replay i = -10, -11 (j = 4, 5), keeping w(-10), w(-11) on 2 of the 4 free wires!
        kept = {}
        for i in (-10, -11):
            j = -(i + 6)
            sj = r[i + 10]
            wi = _compute_tap_cout(c, sj, div[j - 1], div[j])
            c.xor(r[-5], ONE, sj)
            a0 = div[j + 1]
            c.cx(wi, r[-5]); c.cx(wi, a0)
            c.cx(wi, r[-4]); c.ccx(r[-5], a0, r[-4])
            c.cx(wi, a0); c.cx(wi, r[-5])
            c.xor(r[-4], div[j + 2])
            c.xor(r[-5], ONE, sj)
            c.xor(r[-5], wi, a0)
            kept[i] = wi
        # Now 2 free wires remain! Pay debts of r[-5], r[-4], undo do_im12 (needs 2 free wires: w12 & cm4)!
        c.z(r[-5], b_rm5)
        c.z(r[-4], b_rm4)
        do_im12()
        # Undo i = -11, -10 consuming kept[i]!
        for i in (-11, -10):
            j = -(i + 6)
            sj = r[i + 10]
            tgt = [r[t] for t in range(-5, i + 10)]
            c_in, a_lo = div[j - 1], div[j]
            src_hi = div[j + 1:] + [None]
            wi = kept[i]; di = debts_b[i]
            for z in tgt: c.xor(z, ONE, sj)
            c.flip(tgt)
            NW.game_add(c, src_hi, tgt, wi, di, len(c.free))
            c.flip(tgt)
            for z in tgt: c.xor(z, ONE, sj)
            _erase_tap_cout(c, sj, c_in, a_lo, wi)

    c.install(bundle_start, restore_tail)
    c.x(r[15])
    return [r[t] for t in range(-3, 16)]  # LSB..MSB = r[-3..15], 19 bits signed D = ~out!


def self_test():
    from screen_front import norm_root_m7_full
    from screen_p021_3m import div1_tapered_m7
    rng = np.random.default_rng(2028)
    xs = np.concatenate([
        np.arange(1, 300, dtype=np.int64),
        rng.integers(1, 3133453, 2500, dtype=np.int64),
    ])
    k, q, dl = norm_root_m7_full(xs)
    v_val = q - 128

    c = Tape(36)
    c.rare = 35
    c.reclaim([22, 23, 24, 25, 35])  # 27 live: delta(0..14), v(15..21), F(22..25), rare(35)
    D_wires = div1_tapered_f5(c, list(range(15)), list(range(15, 22)))
    assert len(D_wires) == 19 and c.peak <= 36 and len(c.free) == 5, (len(D_wires), c.peak, len(c.free))
    s = c.summary()
    fwd_t, rev_t = s[0][3], s[0][4]

    D_ref, w1 = div1_tapered_m7(q, dl, f=5)
    assert w1 == 0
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
        assert np.array_equal(D_got, D_ref), f"MISMATCH: max={np.max(np.abs(D_got-D_ref))}"
        sim.run(undo)
        assert np.array_equal(sim.q, start_q), "State not restored!"
        assert not np.any(sim.sign), f"Residual signs: {np.sum(sim.sign)}"
    print(
        f"VERIFIED DIV1_tapered_f5: peak={c.peak}, fwd={fwd_t:.2f}, rev={rev_t:.2f}, "
        f"TOTAL={fwd_t+rev_t:.2f} T (vs skip 320.50 T -> {fwd_t+rev_t-320.50:+.2f} T; vs next/virtual 257 T -> {fwd_t+rev_t-257.0:+.2f} T!) [3 seeds x {len(xs)} PASS]",
        flush=True,
    )


if __name__ == "__main__":
    self_test()
