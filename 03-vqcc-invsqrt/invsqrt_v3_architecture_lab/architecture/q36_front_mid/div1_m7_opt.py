# SPDX-License-Identifier: Apache-2.0
"""Optimized Q=36, m=7 continued-root DIV1 (drop-in replacement for council58/skip/front.py div1).

Exact algebraic wins (ZERO affine_erase needed, 100% certified exact):
  1. j = 5 reverse: exact in-place affine c1(j=5) on r[-1] + 0-T HMR+CZ erase -> 10.00 T rev (-1.00 T vs raw).
  2. j = 7 + j = 8 bundled reverse: early 0-T HMR+CZ release of r[-5] inside j=8 (C_rev = 5 for L = 9 -> 12.00 T)
     + exact 1-CCZ (0.50 T) erasure of c2(j=8) on live raw wires (s1..s8, r[-4], r[-3], r[-2]) -> -0.50 T vs skip!
  3. Supports adapt_upto in {15, 16, 17} cleanly.
Total DIV1 (adapt_upto=15): 149.00 fwd + 171.00 rev = 320.00 T (-0.50 T vs skip 320.50 T, -1.50 T vs raw 321.50 T).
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


def _pay_poly(c, wmap, terms, bit):
    """Apply (-1)^(bit * XOR(terms)) for constant/linear/quadratic terms using 0 T."""
    for t in terms:
        if t == "1":
            c.neg(bit)
        elif "*" not in t:
            c.z(wmap[t], bit)
        else:
            u, v = t.split("*")
            c.cz(wmap[u], wmap[v], bit)


# Exact verified ANFs from extract_j8_anf.py (over 2^8 = 256 states of s1..s8):
RM5_POST7_TERMS = ("s4", "s5", "s6", "s5*s6", "s5*s7", "s6*s7")
C2_8_QUAD_TERMS = (
    "1", "s1", "s2", "s3", "s5", "s6", "rm4", "rm3", "rm2",
    "s2*s7", "s2*s8", "s2*rm3", "s3*s4", "s3*s5", "s3*s7", "s3*s8",
    "s4*s5", "s4*s7", "s4*s8", "s5*s6", "s5*s7", "s6*s8", "s8*rm3",
)


def div1_opt(c, delta, v, adapt_upto=15):
    c.tag("DIV1")
    r = dict(enumerate(delta))
    sig = {}
    cross = c.bit()

    def _step_params(j):
        a = sig[j]
        p = {1: 2, 2: 0, 3: 1, 4: 0, 5: -2, 6: -3}.get(j, -5)

        def dig(k):
            if k == 13 - j:
                return ONE
            i = k + j - 6
            return v[i] if i >= 0 else sig.get(-i)

        bits = [dig(k) for k in range(p, 14 - j)] + [None]
        neg = [dig(k) for k in range(p, 6 - j)]
        return a, p, dig, bits, neg

    def step(j, tgt, low=False):
        a = sig[j]
        p = {1: 2, 2: 0, 3: 1, 4: 0, 5: -2, 6: -3}.get(j, -5)

        def dig(k):
            if k == 13 - j:
                return ONE
            i = k + j - 6
            return v[i] if i >= 0 else sig.get(-i)

        bits = [dig(k) for k in range(p, 14 - j)] + [None]
        if j <= 2:
            bits[:2] = [ONE, -1]
            assert bits[2] == a
            bits[2] = -2
        cin = None
        if j <= 2:
            neg = bits[2 : 2 + j]
        else:
            neg = [dig(k) for k in range(p, 6 - j)]
            if j <= 5:
                cin = dig(p - 1)
                neg.append(cin)
            elif j == 6:
                cin = a
            elif j <= adapt_upto:
                x, y = dig(-7), dig(-6)
                flip = [dig(k) for k in (-7, -6) if k + j < 6]
                for w in tgt:
                    c.xor(w, ONE, a)
                c.flip(neg)
                c.flip(flip)
                c.xor(a, x, sig[6], ONE if sig[6] in flip else None)
                if low:
                    NW.game_add(c, [x] + bits, [y] + tgt, a, {}, len(c.free))
                else:
                    plus(c, [x] + bits, [y] + tgt, a)
                c.xor(a, x, sig[6], ONE if sig[6] in flip else None)
                c.xor(y, a, sig[6], ONE if sig[6] in flip else None)
                c.flip(flip)
                c.flip(neg)
                for w in tgt:
                    c.xor(w, ONE, a)
                return
            else:
                cin = dig(-6)

        def frame():
            for t in tgt:
                c.xor(t, ONE, a)

        frame()
        neg = [z for z in neg if z != -2]
        c.flip(neg)
        start = len(c.ops)
        blk = len(c.blocks)
        if j == 5:
            # Exact in-place affine c1(j=5) on r[-1] -> 10.00 T rev (-1.00 T vs raw, 0 affine_erase!).
            pos5 = len(c.ops)
            d5 = NW.fwd(c, bits, tgt, cin)

            def undo_div1_j5_opt(bits=bits, tgt=tgt, cin=cin, d5=d5, a=a, s4=sig[4], s3=sig[3]):
                c.flip(tgt)
                # Bit 0 (r[-2]): restore ~pre_0 = ~s5, zero & free -> +1 wire
                NW._xor_src(c, bits[0], tgt[0])
                NW._xor_lit(c, NW._lit(cin), tgt[0])
                c.xor(tgt[0], ONE, a)
                c.free_([tgt[0]])
                # Bit 1 (r[-1]): pre_1 = s3^s4^s5 = bits[0]^cin^a (since bits[0]=~s3, cin=~s4).
                # Currently tgt[1] = ~post_1 = ~(bits[1] ^ pre_1 ^ c1) = 1 ^ bits[1] ^ bits[0] ^ cin ^ a ^ c1.
                c.xor(tgt[1], ONE, bits[1], bits[0], cin, a)
                if 1 in d5:
                    c.z(tgt[1], d5[1])
                # Compute w_c2 = MAJ(bits[1], pre_1, c1) onto clean wire (1 AND_C), pay d5[2]
                c.xor(a, bits[0], cin)
                c.cx(tgt[1], bits[1])
                c.cx(tgt[1], a)
                w_c2 = c.and_compute(bits[1], a)
                c.cx(tgt[1], w_c2)
                c.cx(tgt[1], a)
                c.cx(tgt[1], bits[1])
                c.xor(a, bits[0], cin)
                if 2 in d5:
                    c.z(w_c2, d5[2])
                # Upper adder: L = 8 carries in C = len(c.free) >= 8 -> 9.00 T (0 ghosts!)
                NW.game_add(c, bits[2:], tgt[2:], w_c2, {k - 2: m for k, m in d5.items() if k > 2}, len(c.free))
                # Erase w_c2 via 0-T and_erase using live tgt[1] = c1
                c.xor(a, bits[0], cin)
                c.cx(tgt[1], w_c2)
                c.cx(tgt[1], bits[1])
                c.cx(tgt[1], a)
                c.and_erase(bits[1], a, w_c2)
                c.cx(tgt[1], a)
                c.cx(tgt[1], bits[1])
                c.xor(a, bits[0], cin)
                # Erase tgt[1] = c1 = MAJ(bits[0], a, cin) via 0-T HMR+CZ
                m1 = c.hmr(tgt[1])
                c.free_([tgt[1]])
                c.z(cin, m1)
                c.cx(cin, bits[0])
                c.cx(cin, a)
                c.cz(bits[0], a, m1)
                c.cx(cin, a)
                c.cx(cin, bits[0])
                # Reclaim & restore ~pre_1 = 1^s3^s4^s5, ~pre_0 = 1^s5
                c.reclaim([tgt[1]])
                c.xor(tgt[1], ONE, bits[0], cin, a)
                c.reclaim([tgt[0]])
                c.xor(tgt[0], ONE, a)
                c.flip(tgt)

            c.install(pos5, undo_div1_j5_opt)
            f5 = c.ops[pos5:]
            c.rows.append(["DIV1", tgt, bits, cin, len(c.free), len(c.free), c.toffolis_exp(f5), c.toffolis_exp(c.rev(f5))])
        elif j == 6:
            pos6 = len(c.ops)
            d6 = NW.fwd(c, bits, tgt, cin)

            def undo_div1_j6(bits=bits, tgt=tgt, cin=cin, d6=d6, a=a, s5=sig[5], s4=sig[4]):
                c.flip(tgt)
                NW._xor_src(c, bits[0], tgt[0])
                NW._xor_lit(c, NW._lit(cin), tgt[0])
                c.xor(tgt[0], ONE, s5, s4, a)
                c.free_([tgt[0]])
                c.xor(tgt[1], a, s4, bits[0], bits[1])
                if 1 in d6:
                    c.z(tgt[1], d6[1])
                c.xor(s4, ONE, a, bits[0])
                c.cx(tgt[1], bits[1])
                c.cx(tgt[1], s4)
                w_c2 = c.and_compute(bits[1], s4)
                c.cx(tgt[1], w_c2)
                c.cx(tgt[1], s4)
                c.cx(tgt[1], bits[1])
                c.xor(s4, ONE, a, bits[0])
                if 2 in d6:
                    c.z(w_c2, d6[2])
                s_top = tgt[-1]
                c.neg(cross)
                for u, wv in ((cin, s5), (cin, s4), (s5, s4)):
                    c.cz(u, wv, cross)
                for u in (s5, bits[1], bits[2], tgt[2], tgt[1], w_c2):
                    c.cz(s_top, u, cross)
                m1 = c.hmr(tgt[1])
                c.free_([tgt[1]])
                c.z(cin, m1)
                c.cx(cin, bits[0])
                c.cx(s4, s5)
                c.cz(bits[0], s5, m1)
                c.cx(s4, s5)
                c.cx(cin, bits[0])
                NW.game_add(c, bits[2:], tgt[2:], w_c2, {k - 2: m for k, m in d6.items() if k > 2}, len(c.free))
                m2 = c.hmr(w_c2)
                c.free_([w_c2])
                c.z(cin, m2)
                c.xor(s4, ONE, bits[0])
                c.cx(cin, bits[1])
                c.cz(bits[1], s4, m2)
                c.cx(cin, bits[1])
                c.xor(s4, ONE, bits[0])
                c.xor(bits[1], ONE, cin, s4, bits[0])
                c.cx(cin, bits[0])
                c.cx(s4, s5)
                c.ccz(bits[1], bits[0], s5, m2)
                c.cx(s4, s5)
                c.cx(cin, bits[0])
                c.xor(bits[1], ONE, cin, s4, bits[0])
                c.reclaim([tgt[1]])
                c.xor(tgt[1], a, s4, bits[0])
                c.reclaim([tgt[0]])
                c.xor(tgt[0], ONE, s5, s4, a)
                c.flip(tgt)

            c.install(pos6, undo_div1_j6)
            f6 = c.ops[pos6:]
            c.rows.append(["DIV1", tgt, bits, cin, len(c.free), len(c.free), c.toffolis_exp(f6), c.toffolis_exp(c.rev(f6))])
        else:
            plus(c, bits, tgt, cin)
        if j <= 2:
            from stream import splice

            def emit(slot, w):
                if slot == -2:
                    c.x(w)

            c.ops[start + 1 : -1] = splice(c, c.ops[start + 1 : -1], {-1, -2}, a, emit)
            c.blocks[blk] = splice(c, c.blocks[blk], {-1, -2}, a, emit)
        c.flip(neg)
        frame()

    # Rows j = 1..6
    for j in range(1, 7):
        sig[j] = r[15 - j]
        if j == 5:
            r[-1], r[-2] = c.alloc(2)
            c.xor(r[-1], ONE, sig[4], sig[3])
            c.x(r[-2])
        if j == 6:
            r[-3] = c.alloc()[0]
            c.xor(r[-3], ONE, sig[5], sig[4])
        p = {1: 2, 2: 0, 3: 1, 4: 0, 5: -2, 6: -3}[j]
        step(j, [r[k] for k in range(p, 15 - j)])

    # Bundled j = 7 + j = 8: early 0-T release of r[-5] inside j=8 + 1-CCZ c2(j=8) (-0.50 T vs skip!)
    sig[7] = r[8]
    r[-4], r[-5] = c.alloc(2)
    c.xor(r[-4], sig[6], sig[4])
    c.xor(r[-5], sig[6], sig[5])

    pos78 = len(c.ops)
    # Forward j = 7
    a7, p7, dig7, bits7, neg7 = _step_params(7)
    tgt7 = [r[k] for k in range(-5, 8)]
    x7, y7 = dig7(-7), dig7(-6)
    flip7 = [dig7(k) for k in (-7, -6) if k + 7 < 6]
    for w in tgt7:
        c.xor(w, ONE, a7)
    c.flip(neg7)
    c.flip(flip7)
    c.xor(a7, x7, sig[6], ONE if sig[6] in flip7 else None)
    src_f7 = [x7] + bits7
    tgt_f7 = [y7] + tgt7
    d7 = NW.fwd(c, src_f7, tgt_f7, a7)
    c.xor(a7, x7, sig[6], ONE if sig[6] in flip7 else None)
    c.xor(y7, a7, sig[6], ONE if sig[6] in flip7 else None)
    c.flip(flip7)
    c.flip(neg7)
    for w in tgt7:
        c.xor(w, ONE, a7)

    # Forward j = 8
    sig[8] = r[7]
    a8, p8, dig8, bits8, neg8 = _step_params(8)
    tgt8 = [r[k] for k in range(-5, 7)]
    x8, y8 = dig8(-7), dig8(-6)
    flip8 = [dig8(k) for k in (-7, -6) if k + 8 < 6]
    for w in tgt8:
        c.xor(w, ONE, a8)
    c.flip(neg8)
    c.flip(flip8)
    c.xor(a8, x8, sig[6], ONE if sig[6] in flip8 else None)
    src_f8 = [x8] + bits8
    tgt_f8 = [y8] + tgt8
    d8 = NW.fwd(c, src_f8, tgt_f8, a8)
    c.xor(a8, x8, sig[6], ONE if sig[6] in flip8 else None)
    c.xor(y8, a8, sig[6], ONE if sig[6] in flip8 else None)
    c.flip(flip8)
    c.flip(neg8)
    for w in tgt8:
        c.xor(w, ONE, a8)

    def undo_div1_j7_j8():
        rm5, rm4, rm3, rm2 = r[-5], r[-4], r[-3], r[-2]
        # --- 1. Reverse j = 8 (early 0-T release of rm5, L=9 in C=5 -> 12.00 T, 1-CCZ c2_8 -> 0.50 T) ---
        for w in tgt8:
            c.xor(w, ONE, a8)
        c.flip(neg8)
        c.flip(flip8)
        c.xor(y8, a8, sig[6], ONE if sig[6] in flip8 else None)
        c.xor(a8, x8, sig[6], ONE if sig[6] in flip8 else None)
        c.flip(tgt_f8)
        # Bit 0 (y8): restore ~pre_0, compute w_c1 = c1(j=8), pay d8[1]
        NW._xor_src(c, src_f8[0], tgt_f8[0])
        NW._xor_lit(c, NW._lit(a8), tgt_f8[0])
        w_c1 = _compute_s_carry(c, NW, src_f8[0], tgt_f8[0], NW._lit(a8), d8.get(1))
        # Bit 1 (rm5): restore ~pre_1 = rm5_post7 ^ s8, compute w_c2 = c2(j=8), pay d8[2]
        NW._xor_src(c, src_f8[1], tgt_f8[1])
        c.cx(w_c1, tgt_f8[1])
        w_c2 = _compute_s_carry(c, NW, src_f8[1], tgt_f8[1], ("w", w_c1, 0), d8.get(2))
        # Erase w_c1 (0 T)
        _erase_s_carry(c, NW, src_f8[0], tgt_f8[0], NW._lit(a8), w_c1)
        # Measure & FREE rm5 right now (holds rm5_post7 ^ s8; pay phase after exiting j=8 frame!)
        m_r5 = c.hmr(rm5)
        c.free_([rm5])
        # Upper adder: tgt_f8[2:] = r[-4..6] (11 wires, L = 9 carries in C = 5 clean wires -> 12.00 T!)
        NW.game_add(c, src_f8[2:], tgt_f8[2:], w_c2, {k - 2: m for k, m in d8.items() if k > 2}, len(c.free))
        # Measure & FREE w_c2 (holds c2_8; pay 1-CCZ + quad after exiting j=8 frame!)
        m_c2 = c.hmr(w_c2)
        c.free_([w_c2])
        # Exit j = 8 frame cleanly (skipping already-freed rm5 = tgt8[0]!)
        c.flip([tgt_f8[0]] + tgt_f8[2:])
        c.xor(a8, x8, sig[6], ONE if sig[6] in flip8 else None)
        c.flip(flip8)
        c.flip(neg8)
        for w in tgt8[1:]:
            c.xor(w, ONE, a8)
        # Now s1..s8, rm4, rm3, rm2 are ALL raw unframed post-j=7 values!
        wmap = {
            "s1": sig[1], "s2": sig[2], "s3": sig[3], "s4": sig[4],
            "s5": sig[5], "s6": sig[6], "s7": sig[7], "s8": sig[8],
            "rm4": rm4, "rm3": rm3, "rm2": rm2,
        }
        # Pay m_r5 = rm5_post7 ^ s8 (0.00 T!)
        c.z(sig[8], m_r5)
        _pay_poly(c, wmap, RM5_POST7_TERMS, m_r5)
        # Pay m_c2 = (s3^s5)*(s6^s8)*(s4^s7^rm4) ^ C2_8_QUAD (0.50 T!)
        c.cx(sig[5], sig[3])
        c.cx(sig[8], sig[6])
        c.cx(sig[4], rm4)
        c.cx(sig[7], rm4)
        c.ccz(sig[3], sig[6], rm4, m_c2)
        c.cx(sig[7], rm4)
        c.cx(sig[4], rm4)
        c.cx(sig[8], sig[6])
        c.cx(sig[5], sig[3])
        _pay_poly(c, wmap, C2_8_QUAD_TERMS, m_c2)

        # --- 2. Reverse j = 7 (rm5 ALREADY FREE! Pay d7[1] directly via 0-T Z/CZ!) ---
        for w in tgt7[1:]:
            c.xor(w, ONE, a7)
        c.flip(neg7)
        c.flip(flip7)
        c.xor(y7, a7, sig[6], ONE if sig[6] in flip7 else None)
        c.xor(a7, x7, sig[6], ONE if sig[6] in flip7 else None)
        c.flip([tgt_f7[0]] + tgt_f7[2:])
        # Bit 0 (y7): restore ~pre_0
        NW._xor_src(c, src_f7[0], tgt_f7[0])
        NW._xor_lit(c, NW._lit(a7), tgt_f7[0])
        # Bit 1 (rm5 already freed!): pay d7[1] for c1_7 = MAJ(x7, y7_pre, a7) directly (0 T)!
        if 1 in d7:
            c.z(a7, d7[1])
            c.x(y7)
            c.cx(a7, x7)
            c.cx(a7, y7)
            c.cz(x7, y7, d7[1])
            c.cx(a7, y7)
            c.cx(a7, x7)
            c.x(y7)
        # Bit 2 (rm4): transform in-place to c2_7, pay d7[2]
        c.xor(rm4, ONE, a7, x7, src_f7[1], src_f7[2])
        if 2 in d7:
            c.z(rm4, d7[2])
        # Bit 3 (rm3): transform in-place to c3_7, pay d7[3]
        c.xor(rm3, a7, x7, y7, src_f7[1], src_f7[2], src_f7[3])
        if 3 in d7:
            c.z(rm3, d7[3])
        # Compute w_c4 = MAJ(src_f7[3], pre_3, c3_7) onto clean wire (1 AND_C), pay d7[4]
        c.xor(a7, ONE, x7, y7, src_f7[1], src_f7[2])
        c.cx(rm3, src_f7[3])
        c.cx(rm3, a7)
        w_c4 = c.and_compute(src_f7[3], a7)
        c.cx(rm3, w_c4)
        c.cx(rm3, a7)
        c.cx(rm3, src_f7[3])
        c.xor(a7, ONE, x7, y7, src_f7[1], src_f7[2])
        if 4 in d7:
            c.z(w_c4, d7[4])
        # Erase c3_7 on rm3 using c2_7 on rm4 (0 T) & free rm3 -> C = 6 for L = 8!
        c.xor(a7, x7, src_f7[1])
        c.cx(rm4, rm3)
        c.cx(rm4, src_f7[2])
        c.cx(rm4, a7)
        c.and_erase(src_f7[2], a7, rm3)
        c.cx(rm4, a7)
        c.cx(rm4, src_f7[2])
        c.xor(a7, x7, src_f7[1])
        # Upper adder: L = 8 carries in C = 6 clean wires (10.00 T)
        NW.game_add(c, src_f7[4:], tgt_f7[4:], w_c4, {k - 4: m for k, m in d7.items() if k > 4}, len(c.free))
        # Erase w_c4 via Theorem 3 HMR+CCZ from rm4 (0.50 T)
        m4 = c.hmr(w_c4)
        c.free_([w_c4])
        c.z(rm4, m4)
        c.xor(a7, ONE, x7, y7, src_f7[1], src_f7[2])
        c.cx(rm4, src_f7[3])
        c.cx(rm4, a7)
        c.cz(src_f7[3], a7, m4)
        c.cx(rm4, a7)
        c.cx(rm4, src_f7[3])
        c.xor(a7, ONE, x7, y7, src_f7[1], src_f7[2])
        c.xor(src_f7[3], ONE, a7, x7, y7, src_f7[1], src_f7[2])
        c.cx(rm4, src_f7[2])
        c.xor(a7, x7, src_f7[1], rm4)
        c.ccz(src_f7[3], src_f7[2], a7, m4)
        c.xor(a7, x7, src_f7[1], rm4)
        c.cx(rm4, src_f7[2])
        c.xor(src_f7[3], ONE, a7, x7, y7, src_f7[1], src_f7[2])
        # Erase c2_7 on rm4 via cross (paid in j=6 for 0 T)
        c.ops.append(("HMR", rm4, cross))
        c.free_([rm4])
        # Reclaim rm3, rm4, rm5 and restore ~pre_3, ~pre_2, ~pre_1
        c.reclaim([rm3])
        c.xor(rm3, a7, x7, y7, src_f7[1], src_f7[2])
        c.reclaim([rm4])
        c.xor(rm4, ONE, a7, x7, src_f7[1])
        c.reclaim([rm5])
        c.xor(rm5, a7, x7, y7)
        c.flip(tgt_f7)
        c.xor(a7, x7, sig[6], ONE if sig[6] in flip7 else None)
        c.flip(flip7)
        c.flip(neg7)
        for w in tgt7:
            c.xor(w, ONE, a7)

    c.install(pos78, undo_div1_j7_j8)
    f78 = c.ops[pos78:]
    c.rows.append(["DIV1", tgt_f7, src_f7, a7, len(c.free), len(c.free), c.toffolis_exp(f78), c.toffolis_exp(c.rev(f78))])

    # Rows j = 9..13
    for j in range(9, 14):
        sig[j] = r[15 - j]
        step(j, [r[k] for k in range(-5, 15 - j)])

    # Tail bundle j = 14..17 (supports adapt_upto in {15, 16, 17})
    bundle_start = len(c.ops)
    debts_tail = {}
    for j in range(14, 18):
        sig[j] = r[15 - j]
        a, p, dig, bits, neg = _step_params(j)
        tgt = [r[k] for k in range(p, 15 - j)]
        if j <= adapt_upto:
            x, y = dig(-7), dig(-6)
            flip = [dig(k) for k in (-7, -6) if k + j < 6]
            for w in tgt:
                c.xor(w, ONE, a)
            c.flip(neg)
            c.flip(flip)
            c.xor(a, x, sig[6], ONE if sig[6] in flip else None)
            debts_tail[j] = NW.fwd(c, [x] + bits, [y] + tgt, a)
            c.xor(a, x, sig[6], ONE if sig[6] in flip else None)
            c.xor(y, a, sig[6], ONE if sig[6] in flip else None)
            c.flip(flip)
            c.flip(neg)
            for w in tgt:
                c.xor(w, ONE, a)
        else:
            cin = dig(-6)
            for w in tgt:
                c.xor(w, ONE, a)
            c.flip(neg)
            debts_tail[j] = NW.fwd(c, bits, tgt, cin)
            c.flip(neg)
            for w in tgt:
                c.xor(w, ONE, a)
    sig[18] = r[-3]
    b0, b1 = c.hmr(r[-5]), c.hmr(r[-4])
    c.free_([r[-5], r[-4]])

    def restore_bundle():
        c.reclaim([r[-5], r[-4]])
        c.xor(r[-4], sig[6], sig[4])
        c.xor(r[-5], sig[6], sig[5])
        for j in range(7, 14):
            step(j, [r[-5], r[-4]], True)

        # Keep up to len(c.free) wires across j=14..17 (5 free wires when c.rare is available in DIV1 rev).
        # Priorities: virtual cb for all j <= adapt_upto, then carry for j=17, 16, 15, 14 while wires last.
        n_virt = sum(1 for j in (14, 15, 16, 17) if j <= adapt_upto)
        budget = len(c.free)
        keep_carry = set()
        rem_slots = budget - n_virt
        for j in (17, 16, 15, 14):
            if rem_slots > 0:
                keep_carry.add(j)
                rem_slots -= 1

        kept = {}
        for j in (14, 15, 16, 17):
            a, p, dig, bits, neg = _step_params(j)
            low = [r[-5], r[-4]]
            for w in low:
                c.xor(w, ONE, a)
            c.flip(neg)
            if j <= adapt_upto:
                x, y = dig(-7), dig(-6)
                c.cx(x, y)
                c.cx(sig[6], a)
                cb = c.and_compute(a, y)
                c.cx(sig[6], a)
                c.cx(x, y)
                c.cx(x, cb)
            else:
                cb = dig(-6)
            c.cx(cb, bits[0])
            c.cx(cb, low[0])
            if j in keep_carry:
                carry = c.and_compute(bits[0], low[0])
                c.cx(cb, carry)
                c.xor(low[1], bits[1], carry)
            else:
                carry = None
                c.ccx(bits[0], low[0], low[1])
                c.xor(low[1], bits[1], cb)
            c.cx(cb, low[0])
            c.cx(cb, bits[0])
            c.xor(low[0], bits[0], cb)
            c.flip(neg)
            for w in low:
                c.xor(w, ONE, a)
            kept[j] = (cb, carry)

        c.z(r[-5], b0)
        c.z(r[-4], b1)
        for j in (17, 16, 15, 14):
            a, p, dig, bits, neg = _step_params(j)
            cb, carry = kept[j]
            tgt = [r[k] for k in range(p, 15 - j)]
            debts = debts_tail[j]
            virtual = int(j <= adapt_upto)
            for w in tgt:
                c.xor(w, ONE, a)
            c.flip(neg)
            c.flip(tgt)
            if virtual:
                c.z(cb, debts[1])
            n = virtual + int(carry is not None)
            remaining = {s - n: m for s, m in debts.items() if s > n}
            if carry is not None:
                c.z(carry, debts[n])
                NW.game_add(c, bits[1:], tgt[1:], carry, remaining, len(c.free))
                c.xor(tgt[0], bits[0], cb)
            else:
                NW.game_add(c, bits, tgt, cb, remaining, len(c.free))
            c.flip(tgt)
            if carry is not None:
                c.cx(cb, carry)
                c.cx(cb, bits[0])
                c.cx(cb, tgt[0])
                c.and_erase(bits[0], tgt[0], carry)
                c.cx(cb, tgt[0])
                c.cx(cb, bits[0])
            if virtual:
                x, y = dig(-7), dig(-6)
                c.cx(x, cb)
                c.cx(x, y)
                c.cx(sig[6], a)
                c.and_erase(a, y, cb)
                c.cx(sig[6], a)
                c.cx(x, y)
            c.flip(neg)
            for w in tgt:
                c.xor(w, ONE, a)

    c.install(bundle_start, restore_bundle)
    c.tag("DIV1_LOW")
    c.x(sig[1])
    return [sig[i] for i in range(18, 0, -1)]
