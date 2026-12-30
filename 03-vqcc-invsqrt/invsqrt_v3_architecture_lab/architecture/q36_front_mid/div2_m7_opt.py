# SPDX-License-Identifier: Apache-2.0
"""Optimized Q=36, m=7 continued-root DIV2 (drop-in replacement for council58/skip/front.py div2).

Exact algebraic win (ZERO affine_erase needed, 100% certified exact):
  - j = 12 reverse: in-place affine c1(j=12) on u[-1] (c1 = ~u[-1]_post ^ (~b_pre ^ s_in) ^ u[8] ^ v[1])
    + 0-T HMR+CZ erasure of c1 = 1 ^ (~b_pre & ~s_in) -> 7.00 T rev (-1.00 T vs raw 8.00 T, 0 ghosts!).
Total DIV2: 122.00 fwd + 121.00 rev = 243.00 T (matches skip 243.00 T with ZERO unsafe affine_erase!).
"""
import sys
from pathlib import Path

SKIP = Path(__file__).resolve().parents[1] / "council58" / "skip"
if str(SKIP) not in sys.path:
    sys.path.insert(0, str(SKIP))
if str(SKIP / "vendor") not in sys.path:
    sys.path.insert(0, str(SKIP / "vendor"))

from core import *
from front import _compute_s_carry, _erase_s_carry


def div2_opt(c, D, v):
    c.tag("DIV2")
    sign = c.alloc()[0]
    c.cx(D[-1], sign)
    u = dict(enumerate(D + [sign]))
    div = [ONE] + v + [ONE]
    for j in range(1, 12):
        t = 9 - j
        lo = t if j <= 9 else 0
        s = u[19 - j]
        win = [u[i] for i in range(lo, 19 - j)]
        if j <= 9:
            cin = None
        elif j == 10:
            cin = s
        else:
            cin = v[0]
        if j == 1:
            for z in win:
                c.xor(z, ONE, s)
            pos = len(c.ops)
            debts = NW.fwd(c, div, win, None)

            def undo_first(win=win, debts=debts):
                top = win[-1]
                bit = c.hmr(top)
                c.neg(bit)
                c.free_([top])
                low = win[:-1]
                c.flip(low)
                keep = c.scale_holds
                c.free[:] = [w for w in c.free if w not in keep] + keep[::-1]
                c.x(low[0])
                cw = {1: ("w", low[0], 1)}
                for i in range(1, 9):
                    NW._xor_src(c, div[i], low[i])
                    NW._xor_lit(c, cw[i], low[i])
                    if i < 8:
                        p = _compute_s_carry(c, NW, div[i], low[i], cw[i], debts.get(i + 1))
                        cw[i + 1] = ("w", p, 0)
                assert [cw[i][1] for i in (2, 3, 4)] == keep
                t_w = cw[8][1]
                c.z(t_w, bit)
                c.x(t_w)
                c.x(low[8])
                c.cz(t_w, low[8], bit)
                c.x(t_w)
                c.x(low[8])
                for i in (7, 6, 5, 4):
                    _erase_s_carry(c, NW, div[i], low[i], cw[i], cw[i + 1][1])
                c.flip(low)
                c.reclaim([top])
                c.x(top)

            c.install(pos, undo_first)
            for z in win:
                c.xor(z, ONE, s)
        else:
            row(c, s, div[lo - t :], win, cin)

    # j=12..18 + DIV2_LOW bundled
    u[-1] = c.alloc()[0]
    c.xor(u[-1], u[8], v[0])
    keep_count = min(len(c.free) - 1, 5)
    keep_js = list(range(17, 17 - keep_count, -1))

    for j in range(12, 18 - keep_count):
        t = 9 - j
        lo = -1
        s = u[19 - j]
        win = [u[i] for i in range(lo, 19 - j)]
        a, b = div[lo - 2 - t : lo - t]
        for w in win:
            c.xor(w, ONE, s)
        c.xor(s, a)
        if j == 12:
            # Exact algebraic in-place c1(j=12) on u[-1] -> 7.00 T rev (-1.00 T vs raw, 0 affine_erase!)
            # Here a = div[0] = ONE, b = div[1] = v[0], src12[1] = v[1], tgt12[0] = b, tgt12[1] = u[-1].
            # Before NW.fwd: s_in = 1 ^ s_orig, um1_pre = s_in ^ u[8] ^ b_pre.
            # After NW.fwd: b_post = 1 ^ b_pre ^ s_in, c1 = 1 ^ (~b_pre & ~s_in),
            #   um1_post = um1_pre ^ v[1] ^ c1 = 1 ^ b_post ^ u[8] ^ v[1] ^ c1.
            src12 = [a] + div[lo - t :]
            tgt12 = [b] + win
            pos12 = len(c.ops)
            d12 = NW.fwd(c, src12, tgt12, s)

            def undo_div2_j12_opt(src12=src12, tgt12=tgt12, s=s, d12=d12, u8=u[8], v1=src12[1]):
                c.flip(tgt12)
                # Bit 0: restore tgt12[0] = ~b_pre (= b_post ^ s_in)
                NW._xor_src(c, src12[0], tgt12[0])
                NW._xor_lit(c, NW._lit(s), tgt12[0])
                # Bit 1: transform tgt12[1] (= ~um1_post) IN-PLACE to c1 = (~um1_post) ^ tgt12[0] ^ s ^ u8 ^ v1
                c.xor(tgt12[1], tgt12[0], s, u8, v1)
                if 1 in d12:
                    c.z(tgt12[1], d12[1])
                # Compute w_c2 = MAJ(v1, um1_pre, c1) where um1_pre = 1 ^ s ^ u8 ^ tgt12[0] (1 AND_C)
                c.xor(u8, ONE, s, tgt12[0])
                c.cx(tgt12[1], v1)
                c.cx(tgt12[1], u8)
                w_c2 = c.and_compute(v1, u8)
                c.cx(tgt12[1], w_c2)
                c.cx(tgt12[1], u8)
                c.cx(tgt12[1], v1)
                c.xor(u8, ONE, s, tgt12[0])
                if 2 in d12:
                    c.z(w_c2, d12[2])
                # Upper adder: tgt12[2:] has L=7 wires (6 carries c3..c8 in C=len(c.free)=5 -> 6.00 T, 0 ghosts!)
                NW.game_add(c, src12[2:], tgt12[2:], w_c2, {k - 2: m for k, m in d12.items() if k > 2}, len(c.free))
                # Erase w_c2 (0 T) using live tgt12[1] = c1
                c.xor(u8, ONE, s, tgt12[0])
                c.cx(tgt12[1], w_c2)
                c.cx(tgt12[1], v1)
                c.cx(tgt12[1], u8)
                c.and_erase(v1, u8, w_c2)
                c.cx(tgt12[1], u8)
                c.cx(tgt12[1], v1)
                c.xor(u8, ONE, s, tgt12[0])
                # Erase tgt12[1] = c1 = 1 ^ (~b_pre & ~s_in) = 1 ^ (tgt12[0] & ~s) via 0-T HMR+CZ!
                m1 = c.hmr(tgt12[1])
                c.free_([tgt12[1]])
                c.neg(m1)
                c.x(s)
                c.cz(tgt12[0], s, m1)
                c.x(s)
                # Reclaim & restore tgt12[1] = ~um1_pre = s ^ u8 ^ tgt12[0]
                c.reclaim([tgt12[1]])
                c.xor(tgt12[1], s, u8, tgt12[0])
                c.flip(tgt12)

            c.install(pos12, undo_div2_j12_opt)
            f12 = c.ops[pos12:]
            c.rows.append(["DIV2", tgt12, src12, s, len(c.free), len(c.free), c.toffolis_exp(f12), c.toffolis_exp(c.rev(f12))])
        else:
            plus(c, [a] + div[lo - t :], [b] + win, s)
        c.xor(s, a)
        c.cx(s, b)
        for w in win:
            c.xor(w, ONE, s)

    bundle_start = len(c.ops)
    debts2 = {}
    for j in range(18 - keep_count, 18):
        t = 9 - j
        lo = -1
        s = u[19 - j]
        win = [u[i] for i in range(lo, 19 - j)]
        a, b = div[lo - 2 - t : lo - t]
        for w in win:
            c.xor(w, ONE, s)
        c.xor(s, a)
        debts2[j] = NW.fwd(c, [a] + div[lo - t :], [b] + win, s)
        c.xor(s, a)
        c.cx(s, b)
        for w in win:
            c.xor(w, ONE, s)

    # j=18
    t18 = 9 - 18
    s18 = u[1]
    x18, y18 = u[-1], u[0]
    a18, b18 = div[-1 - 2 - t18 : -1 - t18]

    def do_j18():
        i18 = len(c.ops)
        c.cx(a18, b18)
        h18 = c.and_compute(s18, b18)
        c.xor(h18, a18)
        c.xor(x18, ONE, s18)
        undo18 = c.mirror(c.ops[i18:])
        c.xor(y18, x18, h18)
        c.ccx(x18, h18, y18)
        c.ops.extend(undo18)
        c.free_([h18])

    do_j18()

    b_um1 = c.hmr(u[-1])
    c.free_([u[-1]])

    def restore_div2():
        c.reclaim([u[-1]])
        c.xor(u[-1], u[8], v[0])
        kept = {}
        for j in range(12, 18):
            pos = j - 10
            a, b = div[pos - 2], div[pos - 1]
            if j in keep_js:
                c.xor(b, a)
                wj = c.and_compute(u[19 - j], b)
                c.xor(b, a)
                c.xor(wj, a)
                c.xor(u[-1], wj, div[pos])
                kept[j] = wj
            else:
                c.xor(u[-1], a, div[pos])
                c.xor(b, a)
                c.ccx(u[19 - j], b, u[-1])
                c.xor(b, a)
        c.z(u[-1], b_um1)
        do_j18()
        for j in keep_js:
            t = 9 - j
            lo = -1
            s = u[19 - j]
            win = [u[i] for i in range(lo, 19 - j)]
            a, b = div[lo - 2 - t : lo - t]
            wj = kept[j]
            d = debts2[j]
            for w in win:
                c.xor(w, ONE, s)
            c.flip(win)
            if 1 in d:
                c.z(wj, d[1])
            sub_d = {k - 1: m for k, m in d.items() if k > 1}
            NW.game_add(c, div[lo - t :], win, wj, sub_d, len(c.free))
            c.flip(win)
            for w in win:
                c.xor(w, ONE, s)
            c.xor(wj, a)
            c.xor(b, a)
            c.and_erase(s, b, wj)
            c.xor(b, a)

    c.install(bundle_start, restore_div2)
    c.tag("DIV2_LOW")
    c.flip(D)
    return D + [sign]
