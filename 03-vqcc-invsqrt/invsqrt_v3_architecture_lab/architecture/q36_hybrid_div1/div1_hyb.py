# SPDX-License-Identifier: Apache-2.0
"""Hybrid Partial-Continued-Root DIV1_hyb(K=5, F1=6, virtual r[-6] dm1) on Tape(36) / Tape(35).

Exact algebraic breakthroughs (ZERO affine_erase, 100% certified exact):
  - j = 1..4 : exact continued-root steps (82.00 T, 0 ghosts, 0 negative wires).
  - j = 5    : exact continued-root step with in-place affine c1 on r[-1] + 0-T HMR+CZ (21.00 T).
  - Freeze carry-free 14-bit tangent divisor D_5 = [ONE, ~s5, ~s4, ~s3, ~s2, ~s1, v0..v6, ONE] (0 gates).
  - j = 6    : r[-6]=1->0, r[-5]=1->s5^s6, r[-4]=1->s4^s6 ALL cost 0 T & 0 wires (deferred to j=7!);
               cin = s6; in-place c1 on r[-2]=1^s3^s4 + 0-T cross repayment of c2_7 (21.50 T).
  - j = 7+8  : bundled reverse with:
               * j=7 has NO mux (cin = ~s5 for cm='s', 12.00 T fwd, -1.00 T vs skip!);
               * r[-5]_post7 = s4^s6 is DEGREE 1 -> in-place c1_8 on r[-5] + 0-T HMR+CZ early release
                 of r[-5] inside j=8 + 1-CCZ c2_8 -> j=8 rev = 13.50 T (-1.00 T vs skip's 14.50 T!);
               * r[-3]_post6 = s3^s4^s5^s6 is DEGREE 1 -> j=7 frees r[-5], r[-4] (C=7), in-place c2_7
                 on r[-3], paid at 0.00 T via cross in j=6 -> j=7 rev = 11.00 T (-0.50 T vs skip!);
               * Total j=7+8 = 48.50 T (24.00 + 24.50) vs div1_m7_opt 51.00 T (-2.50 T!).
  - j = 9..13: telescoping virtual r[-6] = D_5[sh-1] ^ s7 (97.50 T).
  - j = 14..17 + restore_bundle (supports dc in {15, 16, 17}):
               * Replay starts at post-j=7 (r[-5]=s4^s6 0 T, r[-4] 1 AND) -> -1.00 T in restore_bundle!
Total DIV1_hyb(K=5, F1=6, cm='s'):
  - dc = 15 : 316.50 T (-3.50 T vs div1_m7_opt 320.00 T; R33 = +57.09M > skip +56.62M!)
  - dc = 16 : 319.00 T (-1.00 T vs div1_m7_opt 320.00 T)
  - dc = 17 : 321.50 T (+1.50 T vs div1_m7_opt 320.00 T; R33 = +74.41M, unlocks DIV2_m17/m16!)
"""
from __future__ import annotations

import sys
from pathlib import Path

SKIP = Path(__file__).resolve().parents[1] / "council58" / "skip"
for _p in (SKIP, SKIP / "vendor"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from core import ONE, NW, Tape, K, plus  # noqa: E402
from stream import splice  # noqa: E402


def _pay_poly(c, wmap, terms, bit):
    for t in terms:
        if t == "1":
            c.neg(bit)
        elif "*" not in t:
            c.z(wmap[t], bit)
        else:
            u, v = t.split("*")
            c.cz(wmap[u], wmap[v], bit)


# Exact verified ANFs from verify_hyb_cross_anfs.py (over all 2^8 = 256 states of s1..s8):
C2_8_QUAD_S = ("1", "s4", "s3*s6", "s4*s6", "s4*s7", "s5*s7", "s3*s8", "s5*s8")
C2_8_QUAD_1MS = ("1", "s3*s4", "s5", "s4*s5", "s3*s6", "s5*s6", "s3*s7", "s5*s7", "s3*s8", "s5*s8")


def div1_hyb_k5(c, delta, v, cm="s", dc=17):
    """Emit exact reversible Hybrid Partial-Continued-Root DIV1_hyb(K=5, F1=6, virtual r[-6] dm1).

    Args:
      c: Tape(36) (or Tape(35)) at DIV1 entry (15 delta, 7 v, 4 F, 1 rare live).
      delta: 15 wires LSB..MSB = r[0..14].
      v: 7 wires v[0..6].
      cm: 's' (j=7 cin=s7, R33=+74.41M!) or '1ms' (j=7 cin=1^s7, R33=+62.72M).
      dc: drop virtual r[-6] mux after row dc in {15, 16, 17} (rows j > dc use 0-T direct cin = D_5[j-6]).

    Returns:
      D: 18 wires LSB..MSB (same convention as council58/skip div1: [sig[18]..sig[2], ~sig[1]]).
    """
    assert cm in ("s", "1ms") and dc in (15, 16, 17)
    c.tag("DIV1")
    r = dict(enumerate(delta))
    sig = {}
    cross = c.bit()

    # =========================================================================
    # Rows j = 1..5: Exact continued-root steps (82.00 + 21.00 = 103.00 T)
    # =========================================================================
    for j in range(1, 6):
        sig[j] = r[15 - j]
        if j == 5:
            r[-1], r[-2] = c.alloc(2)
            c.xor(r[-1], ONE, sig[4], sig[3])
            c.x(r[-2])
        a = sig[j]
        p = {1: 2, 2: 0, 3: 1, 4: 0, 5: -2}[j]
        tgt = [r[k] for k in range(p, 15 - j)]

        def dig(k, j=j):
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
            neg = [z for z in bits[2 : 2 + j] if z != -2]
        else:
            neg = [dig(k) for k in range(p, 6 - j)]
            cin = dig(p - 1)
            neg.append(cin)

        for t in tgt:
            c.xor(t, ONE, a)
        c.flip(neg)
        start = len(c.ops)
        blk = len(c.blocks)
        if j == 5:
            pos5 = len(c.ops)
            d5 = NW.fwd(c, bits, tgt, cin)

            def undo_j5(bits=bits, tgt=tgt, cin=cin, d5=d5, a=a):
                c.flip(tgt)
                NW._xor_src(c, bits[0], tgt[0])
                NW._xor_lit(c, NW._lit(cin), tgt[0])
                c.xor(tgt[0], ONE, a)
                c.free_([tgt[0]])
                c.xor(tgt[1], ONE, bits[1], bits[0], cin, a)
                if 1 in d5:
                    c.z(tgt[1], d5[1])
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
                NW.game_add(c, bits[2:], tgt[2:], w_c2, {k - 2: m for k, m in d5.items() if k > 2}, len(c.free))
                c.xor(a, bits[0], cin)
                c.cx(tgt[1], w_c2)
                c.cx(tgt[1], bits[1])
                c.cx(tgt[1], a)
                c.and_erase(bits[1], a, w_c2)
                c.cx(tgt[1], a)
                c.cx(tgt[1], bits[1])
                c.xor(a, bits[0], cin)
                m1 = c.hmr(tgt[1])
                c.free_([tgt[1]])
                c.z(cin, m1)
                c.cx(cin, bits[0])
                c.cx(cin, a)
                c.cz(bits[0], a, m1)
                c.cx(cin, a)
                c.cx(cin, bits[0])
                c.reclaim([tgt[1]])
                c.xor(tgt[1], ONE, bits[0], cin, a)
                c.reclaim([tgt[0]])
                c.xor(tgt[0], ONE, a)
                c.flip(tgt)

            c.install(pos5, undo_j5)
            f5 = c.ops[pos5:]
            c.rows.append(["DIV1", tgt, bits, cin, len(c.free), len(c.free), c.toffolis_exp(f5), c.toffolis_exp(c.rev(f5))])
        else:
            plus(c, bits, tgt, cin)
        if j <= 2:
            def emit(slot, w):
                if slot == -2:
                    c.x(w)

            c.ops[start + 1 : -1] = splice(c, c.ops[start + 1 : -1], {-1, -2}, a, emit)
            c.blocks[blk] = splice(c, c.blocks[blk], {-1, -2}, a, emit)
        c.flip(neg)
        for t in tgt:
            c.xor(t, ONE, a)

    # =========================================================================
    # Frozen 14-bit Tangent Divisor D_5 (0 gates!):
    #   D_wire[0] = ONE
    #   D_wire[1..5] = [s5, s4, s3, s2, s1]  (flipped -> b5..b1 = ~s5..~s1)
    #   D_wire[6..12] = v[0..6]              (unflipped)
    #   D_wire[13] = ONE
    # At row j (6..17), bit idx sits at absolute position pos = idx - j (idx = pos + j).
    # =========================================================================
    D_wire = [ONE, sig[5], sig[4], sig[3], sig[2], sig[1]] + list(v) + [ONE]

    def d_bit(j, pos):
        idx = pos + j
        assert 0 <= idx <= 13, (j, pos, idx)
        return D_wire[idx]

    def d_neg(j, pos_list):
        return [D_wire[pos + j] for pos in pos_list if 1 <= pos + j <= 5]

    # =========================================================================
    # Row j = 6 (11.00 fwd + 10.50 rev = 21.50 T):
    #   r[-6]=1->0, r[-5]=1->s5^s6, r[-4]=1->s4^s6 ALL 0 T & 0 wires (deferred!)
    #   cin = s6, allocate only r[-3] = 1^s5^s4.
    #   If cm == 's', pays c2_7 via cross at 0.00 T!
    # =========================================================================
    sig[6] = r[9]
    a6 = sig[6]
    r[-3] = c.alloc()[0]
    c.xor(r[-3], ONE, sig[5], sig[4])
    tgt6 = [r[k] for k in range(-3, 9)]  # 12 wires: r[-3..8]
    bits6 = [d_bit(6, k) for k in range(-3, 8)] + [None]  # [s3, s2, s1, v0..v6, ONE, None]
    neg6 = d_neg(6, range(-3, 8))  # [s3, s2, s1]

    for w in tgt6:
        c.xor(w, ONE, a6)
    c.flip(neg6)
    pos6 = len(c.ops)
    d6 = NW.fwd(c, bits6, tgt6, a6)

    def undo_j6(bits6=bits6, tgt6=tgt6, d6=d6, a6=a6, s5=sig[5], s4=sig[4]):
        c.flip(tgt6)
        # Bit 0 (r[-3]): pre_0 = s5^s4^s6 -> restore ~pre_0 = 1^s5^s4^s6, zero & free -> C=8!
        NW._xor_src(c, bits6[0], tgt6[0])
        NW._xor_lit(c, NW._lit(a6), tgt6[0])
        c.xor(tgt6[0], ONE, s5, s4, a6)
        c.free_([tgt6[0]])
        # Bit 1 (r[-2]): pre_1 = (1^s3^s4)^(1^s6) = (1^bits6[0])^s4^s6 -> in-place c1_6!
        c.xor(tgt6[1], bits6[0], s4, a6, bits6[1])
        if 1 in d6:
            c.z(tgt6[1], d6[1])
        # Compute w_c2 = MAJ(bits6[1], pre_1, c1_6) onto clean wire (1 AND_C, C=7), pay d6[2]
        c.xor(s4, ONE, bits6[0], a6)
        c.cx(tgt6[1], bits6[1])
        c.cx(tgt6[1], s4)
        w_c2 = c.and_compute(bits6[1], s4)
        c.cx(tgt6[1], w_c2)
        c.cx(tgt6[1], s4)
        c.cx(tgt6[1], bits6[1])
        c.xor(s4, ONE, bits6[0], a6)
        if 2 in d6:
            c.z(w_c2, d6[2])
        if cm == "s":
            # Pay cross = c2_7 at 0.00 T (verified across all 2^8 states in verify_hyb_cross_anfs.py)!
            # s_top = tgt6[-1] = s6^s7; tgt6[2]^w_c2 = rm1_p5 ^ s6 ^ b1; bits6[0..2] = [~s3,~s2,~s1]
            s_top = tgt6[-1]
            c.neg(cross)
            c.z(s4, cross)
            c.z(s5, cross)
            c.z(s_top, cross)
            c.cz(bits6[0], s4, cross)
            c.cz(bits6[0], s5, cross)
            c.cz(s4, s5, cross)
            for u in (tgt6[2], w_c2, bits6[2], bits6[1], bits6[0], a6):
                c.cz(s_top, u, cross)
        # Upper adder: tgt6[2:] = r[-1..8] (10 wires, L=9 carries in C=7 -> 9.50 T)
        NW.game_add(c, bits6[2:], tgt6[2:], w_c2, {k - 2: m for k, m in d6.items() if k > 2}, len(c.free))
        # Erase w_c2 via 0-T and_erase using live tgt6[1] = c1_6!
        c.xor(s4, ONE, bits6[0], a6)
        c.cx(tgt6[1], w_c2)
        c.cx(tgt6[1], bits6[1])
        c.cx(tgt6[1], s4)
        c.and_erase(bits6[1], s4, w_c2)
        c.cx(tgt6[1], s4)
        c.cx(tgt6[1], bits6[1])
        c.xor(s4, ONE, bits6[0], a6)
        # Erase tgt6[1] = c1_6 = s6 ^ (bits6[0]^s6)&(s4^s5) via 0-T HMR+CZ!
        m1 = c.hmr(tgt6[1])
        c.free_([tgt6[1]])
        c.z(a6, m1)
        c.cx(a6, bits6[0])
        c.cx(s4, s5)
        c.cz(bits6[0], s5, m1)
        c.cx(s4, s5)
        c.cx(a6, bits6[0])
        # Reclaim & restore ~pre_1, ~pre_0
        c.reclaim([tgt6[1]])
        c.xor(tgt6[1], bits6[0], s4, a6)
        c.reclaim([tgt6[0]])
        c.xor(tgt6[0], ONE, s5, s4, a6)
        c.flip(tgt6)

    c.install(pos6, undo_j6)
    f6 = c.ops[pos6:]
    c.rows.append(["DIV1", tgt6, bits6, a6, len(c.free), len(c.free), c.toffolis_exp(f6), c.toffolis_exp(c.rev(f6))])
    c.flip(neg6)
    for w in tgt6:
        c.xor(w, ONE, a6)

    # =========================================================================
    # Bundled Rows j = 7 + j = 8 (24.00 fwd + 24.50 rev = 48.50 T for cm='s'!)
    # =========================================================================
    sig[7] = r[8]
    a7 = sig[7]
    r[-4], r[-5] = c.alloc(2)
    c.xor(r[-4], sig[4], sig[6])
    c.xor(r[-5], sig[5], sig[6])

    pos78 = len(c.ops)
    # --- Forward j = 7 (12.00 T! NO mux: cin = ~s5 for cm='s', 1^s7 for cm='1ms') ---
    tgt7 = [r[k] for k in range(-5, 8)]  # 13 wires
    bits7 = [d_bit(7, k) for k in range(-5, 7)] + [None]  # [s4, s3, s2, s1, v0..v6, ONE, None]
    neg7 = d_neg(7, range(-5, 7)) + ([sig[5]] if cm == "s" else [])
    for w in tgt7:
        c.xor(w, ONE, a7)
    c.flip(neg7)
    if cm == "s":
        cin7 = sig[5]  # flipped -> b5 = ~s5
        d7 = NW.fwd(c, bits7, tgt7, cin7)
    else:
        c.x(a7)
        d7 = NW.fwd(c, bits7, tgt7, a7)
        c.x(a7)
    c.flip(neg7)
    for w in tgt7:
        c.xor(w, ONE, a7)

    # --- Forward j = 8 (12.00 T! Virtual r[-6] mux(q8, b4, b5) via [x8]+bits8 onto [y8]+tgt8) ---
    sig[8] = r[7]
    a8 = sig[8]
    tgt8 = [r[k] for k in range(-5, 7)]  # 12 wires
    bits8 = [d_bit(8, k) for k in range(-5, 6)] + [None]  # [s3, s2, s1, v0..v6, ONE, None]
    x8, y8 = d_bit(8, -7), d_bit(8, -6)  # sig[5], sig[4]
    neg8 = d_neg(8, range(-7, 6))  # [s5, s4, s3, s2, s1]
    for w in tgt8:
        c.xor(w, ONE, a8)
    c.flip(neg8)
    # q8 = 1^s7^s8 (cm='s') or s7^s8 (cm='1ms') => a_in = x8 ^ q8!
    # Check: cm='1ms' needs c1_8 = b5 ^ (s7^s8)*(b4^b5) = MAJ(b5, b4, b5 ^ s7 ^ s8) -> NO ONE!
    #        cm='s'   needs c1_8 = b4 ^ (s7^s8)*(b4^b5) = MAJ(b5, b4, b5 ^ 1 ^ s7 ^ s8) -> WITH ONE!
    one_q = ONE if cm == "s" else None
    c.xor(a8, x8, a7, one_q)
    d8 = NW.fwd(c, [x8] + bits8, [y8] + tgt8, a8)
    c.xor(a8, x8, a7, one_q)
    c.xor(y8, a8, a7, one_q)
    c.flip(neg8)
    for w in tgt8:
        c.xor(w, ONE, a8)

    def undo_j7_j8():
        rm5, rm4, rm3 = r[-5], r[-4], r[-3]
        # --- 1. Reverse j = 8 (13.50 T: in-place c1_8 on rm5 + 0-T release + 1-CCZ c2_8!) ---
        for w in tgt8:
            c.xor(w, ONE, a8)
        c.flip(neg8)
        c.xor(y8, a8, a7, one_q)
        c.xor(a8, x8, a7, one_q)
        c.flip([y8] + tgt8)
        # Bit 0 (y8 = s4): restore ~pre_0 (= s4 raw!), then restore a8 to raw s8!
        NW._xor_src(c, x8, y8)
        NW._xor_lit(c, NW._lit(a8), y8)
        c.xor(a8, x8, a7, one_q)
        # Now y8 = s4 (raw!), x8 = 1^s5, bits8[0] = 1^s3, a7 = s7, a8 = s8, sig[6] = s6!
        # Bit 1 (rm5):
        #   cm='s'  : rm5_post7 = s4^s6       -> pre_1 = y8 ^ s6 ^ 1 ^ s8 -> ~post_1 = y8^s6^s8^bits8[0] ^ c1_8
        #   cm='1ms': rm5_post7 = s4^s5^s6^s7 -> pre_1 = y8 ^ (1^x8) ^ s6 ^ s7 ^ 1 ^ s8 = y8^x8^s6^s7^s8
        #             -> ~post_1 = 1^y8^x8^s6^s7^s8^bits8[0] ^ c1_8
        if cm == "s":
            c.xor(rm5, y8, sig[6], a8, bits8[0])
        else:
            c.xor(rm5, ONE, y8, x8, sig[6], a7, a8, bits8[0])
        if 1 in d8:
            c.z(rm5, d8[1])
        # Compute w_c2 = MAJ(bits8[0], pre_1, c1_8) onto clean wire (1 AND_C), pay d8[2]
        if cm == "s":
            c.xor(sig[6], ONE, y8, a8)
        else:
            c.xor(sig[6], y8, x8, a7, a8)
        c.cx(rm5, bits8[0])
        c.cx(rm5, sig[6])
        w_c2 = c.and_compute(bits8[0], sig[6])
        c.cx(rm5, w_c2)
        c.cx(rm5, sig[6])
        c.cx(rm5, bits8[0])
        if cm == "s":
            c.xor(sig[6], ONE, y8, a8)
        else:
            c.xor(sig[6], y8, x8, a7, a8)
        if 2 in d8:
            c.z(w_c2, d8[2])
        # Erase rm5 = c1_8 via 0-T HMR+CZ & FREE rm5 -> C = 5 for L = 10!
        #   cm='s'  : c1_8 = 1 ^ s4 ^ (s4^s5)*(s7^s8) = 1 ^ y8 ^ s7 ^ s8 ^ (y8^x8)*(s7^s8)
        #   cm='1ms': c1_8 = 1 ^ s5 ^ (s4^s5)*(s7^s8) = x8 ^ s7 ^ s8 ^ (y8^x8)*(s7^s8)
        m_c1 = c.hmr(rm5)
        c.free_([rm5])
        if cm == "s":
            c.neg(m_c1)
            c.z(y8, m_c1)
        else:
            c.z(x8, m_c1)
        c.z(a7, m_c1)
        c.z(a8, m_c1)
        c.cx(x8, y8)
        c.cx(a8, a7)
        c.cz(y8, a7, m_c1)
        c.cx(a8, a7)
        c.cx(x8, y8)
        # Upper adder: tgt8[1:] = r[-4..6] (11 wires, L = 10 carries in C = 5 -> 12.00 T!)
        NW.game_add(c, bits8[1:], tgt8[1:], w_c2, {k - 2: m for k, m in d8.items() if k > 2}, len(c.free))
        m_c2 = c.hmr(w_c2)
        c.free_([w_c2])
        # Exit j = 8 frame cleanly (skipping already-freed rm5!)
        c.flip([y8] + tgt8[1:])
        c.flip(neg8)
        for w in tgt8[1:]:
            c.xor(w, ONE, a8)
        # Pay m_c2 = c2_8 on raw unframed s3..s8 (1 CCZ = 0.50 T!)
        wmap = {f"s{i}": sig[i] for i in range(1, 9)}
        if cm == "s":
            # (s4^s5) * (s7^s8) * (s3^s4^s6^s7)  -- compute s3^s4^s6^s7 BEFORE mutating s4 and s7!
            c.cx(sig[4], sig[3])
            c.cx(sig[6], sig[3])
            c.cx(sig[7], sig[3])
            c.cx(sig[5], sig[4])
            c.cx(sig[8], sig[7])
            c.ccz(sig[4], sig[7], sig[3], m_c2)
            c.cx(sig[8], sig[7])
            c.cx(sig[5], sig[4])
            c.cx(sig[7], sig[3])
            c.cx(sig[6], sig[3])
            c.cx(sig[4], sig[3])
            _pay_poly(c, wmap, C2_8_QUAD_S, m_c2)
        else:
            # (s4^s5) * (s7^s8) * (s3^s6)
            c.cx(sig[5], sig[4])
            c.cx(sig[8], sig[7])
            c.cx(sig[6], sig[3])
            c.ccz(sig[4], sig[7], sig[3], m_c2)
            c.cx(sig[6], sig[3])
            c.cx(sig[8], sig[7])
            c.cx(sig[5], sig[4])
            _pay_poly(c, wmap, C2_8_QUAD_1MS, m_c2)

        # --- 2. Reverse j = 7 (rm5 ALREADY FREE -> C = 6!) ---
        for w in tgt7[1:]:
            c.xor(w, ONE, a7)
        c.flip(neg7)
        c.flip(tgt7[1:])
        # Current wire values:
        #   bits7[0] = ~s4, bits7[1] = ~s3, bits7[2] = ~s2, bits7[3] = ~s1
        #   sig[5] = ~s5 (if cm=='s') else raw s5; sig[6] = s6, a7 = s7
        # Bit 0 (rm5 already free!): pay d7[1] directly via 0-T Z/CZ!
        if 1 in d7:
            if cm == "s":
                # c1_7 = 1 ^ s5 ^ (s4^s5)*(s6^s7) = sig[5] ^ (bits7[0]^sig[5])*(s6^s7)
                c.z(sig[5], d7[1])
                c.cx(sig[5], bits7[0])
                c.cx(a7, sig[6])
                c.cz(bits7[0], sig[6], d7[1])
                c.cx(a7, sig[6])
                c.cx(sig[5], bits7[0])
            else:
                # c1_7 = 1 ^ s7 ^ (s4^s7)*(s5^s6) -> check!
                # From diag_anf: 1 ^ s4*s5 ^ s4*s6 ^ s7 ^ s5*s7 ^ s6*s7 = 1 ^ s7 ^ (s4^s7)*(s5^s6)
                # In live wires (bits7[0]=~s4, sig[5]=s5, sig[6]=s6, a7=s7):
                #   s4^s7 = 1^bits7[0]^a7 -> 1^a7 ^ (1^bits7[0]^a7)*(s5^s6) = 1^a7^s5^s6 ^ (bits7[0]^a7)*(s5^s6)
                c.neg(d7[1])
                c.z(a7, d7[1]); c.z(sig[5], d7[1]); c.z(sig[6], d7[1])
                c.cx(a7, bits7[0]); c.cx(sig[6], sig[5])
                c.cz(bits7[0], sig[5], d7[1])
                c.cx(sig[6], sig[5]); c.cx(a7, bits7[0])
        # Bit 1 (rm4): pre_1 = (s4^s6)^(1^s7) = bits7[0]^s6^s7 -> ~post_1 = 1^bits7[0]^s6^s7^bits7[1] ^ c1_7
        c.xor(rm4, ONE, bits7[0], sig[6], a7, bits7[1])
        # Erase rm4 = c1_7 via 0-T HMR+CZ & FREE rm4 -> C = 7!
        m_c17 = c.hmr(rm4)
        c.free_([rm4])
        if cm == "s":
            c.z(sig[5], m_c17)
            c.cx(sig[5], bits7[0])
            c.cx(a7, sig[6])
            c.cz(bits7[0], sig[6], m_c17)
            c.cx(a7, sig[6])
            c.cx(sig[5], bits7[0])
        else:
            c.neg(m_c17)
            c.z(a7, m_c17); c.z(sig[5], m_c17); c.z(sig[6], m_c17)
            c.cx(a7, bits7[0]); c.cx(sig[6], sig[5])
            c.cz(bits7[0], sig[5], m_c17)
            c.cx(sig[6], sig[5]); c.cx(a7, bits7[0])
        # Bit 2 (rm3): rm3_post6 = s3^s4^s5^s6 -> pre_2 = s3^s4^s5^s6^1^s7
        #   In live wires: bits7[0]=~s4, bits7[1]=~s3;
        #     cm='s'  : sig[5]=~s5 -> s3^s4^s5 = 1^bits7[1]^bits7[0]^sig[5] -> pre_2 = bits7[1]^bits7[0]^sig[5]^s6^s7
        #     cm='1ms': sig[5]= s5 -> s3^s4^s5 =   bits7[1]^bits7[0]^sig[5] -> pre_2 = 1^bits7[1]^bits7[0]^sig[5]^s6^s7
        #   Transform rm3 (~post_2 = 1^pre_2^bits7[2]^c2_7) IN-PLACE to c2_7!
        if cm == "s":
            c.xor(rm3, ONE, bits7[1], bits7[0], sig[5], sig[6], a7, bits7[2])
        else:
            c.xor(rm3, bits7[1], bits7[0], sig[5], sig[6], a7, bits7[2])
        if 2 in d7:
            c.z(rm3, d7[2])
        # Compute w_c3 = MAJ(bits7[2], pre_2, c2_7) onto clean wire (1 AND_C, C=6), pay d7[3]
        if cm == "s":
            c.xor(sig[6], bits7[1], bits7[0], sig[5], a7)
        else:
            c.xor(sig[6], ONE, bits7[1], bits7[0], sig[5], a7)
        c.cx(rm3, bits7[2])
        c.cx(rm3, sig[6])
        w_c3 = c.and_compute(bits7[2], sig[6])
        c.cx(rm3, w_c3)
        c.cx(rm3, sig[6])
        c.cx(rm3, bits7[2])
        if cm == "s":
            c.xor(sig[6], bits7[1], bits7[0], sig[5], a7)
        else:
            c.xor(sig[6], ONE, bits7[1], bits7[0], sig[5], a7)
        if 3 in d7:
            c.z(w_c3, d7[3])
        # Upper adder: tgt7[3:] = r[-2..7] (10 wires, L = 9 carries in C = 6 -> 10.00 T!)
        NW.game_add(c, bits7[3:], tgt7[3:], w_c3, {k - 3: m for k, m in d7.items() if k > 3}, len(c.free))
        # Erase w_c3 via 0-T and_erase using live rm3 = c2_7!
        if cm == "s":
            c.xor(sig[6], bits7[1], bits7[0], sig[5], a7)
        else:
            c.xor(sig[6], ONE, bits7[1], bits7[0], sig[5], a7)
        c.cx(rm3, w_c3)
        c.cx(rm3, bits7[2])
        c.cx(rm3, sig[6])
        c.and_erase(bits7[2], sig[6], w_c3)
        c.cx(rm3, sig[6])
        c.cx(rm3, bits7[2])
        if cm == "s":
            c.xor(sig[6], bits7[1], bits7[0], sig[5], a7)
        else:
            c.xor(sig[6], ONE, bits7[1], bits7[0], sig[5], a7)
        # Erase rm3 = c2_7:
        if cm == "s":
            # 0.00 T! Paid in undo_j6 via cross!
            c.ops.append(("HMR", rm3, cross))
            c.free_([rm3])
        else:
            # 0.50 T! Direct 1-CCZ (s4^s7)*(s5^s6)*(s3^s4^s6^s7) — wait, check cubic of c2_7 for cm='1ms'!
            # c2_7(1ms) = MAJ(b3, pre1, c1_7) where c1_7 = 1^s7 ^ (s4^s7)*(s5^s6), pre1 = s4^s6^1^s7, b3 = 1^s3
            # So cubic = (s4^s7)*(s5^s6)*(b3^pre1) = (s4^s7)*(s5^s6)*(s3^s4^s6^s7)!
            # Even simpler: pay after exiting frame (or via direct MAJ(bits7[1], pre1, c1_7))!
            m_c27 = c.hmr(rm3)
            c.free_([rm3])
            # Pay c2_7 = MAJ(b3, pre1, c1_7) using 1 CCZ + quad on live wires!
            # Remember: bits7[0]=~s4, bits7[1]=~s3, sig[5]=s5, sig[6]=s6, a7=s7.
            # pre1 = bits7[0]^s6^a7; c1_7 = 1^a7 ^ (1^bits7[0]^a7)*(s5^s6)
            # MAJ(x, y, z) = (x & y) ^ ((x ^ y) & z). Here x=bits7[1], y=bits7[0]^s6^a7, z=c1_7!
            # 1) x & y:
            c.cx(bits7[0], sig[6]); c.cx(a7, sig[6])
            c.cz(bits7[1], sig[6], m_c27)
            c.cx(a7, sig[6]); c.cx(bits7[0], sig[6])
            # 2) (x ^ y) & (1 ^ a7 ^ s5 ^ s6):
            c.cx(bits7[0], bits7[1]); c.cx(sig[6], bits7[1]); c.cx(a7, bits7[1])
            c.z(bits7[1], m_c27)
            c.cz(bits7[1], a7, m_c27)
            c.cz(bits7[1], sig[5], m_c27)
            c.cz(bits7[1], sig[6], m_c27)
            # 3) (x ^ y) & (bits7[0] ^ a7) & (s5 ^ s6): 1 CCZ (0.50 T)!
            c.cx(a7, bits7[0]); c.cx(sig[6], sig[5])
            c.ccz(bits7[1], bits7[0], sig[5], m_c27)
            c.cx(sig[6], sig[5]); c.cx(a7, bits7[0])
            c.cx(a7, bits7[1]); c.cx(sig[6], bits7[1]); c.cx(bits7[0], bits7[1])
        # Reclaim rm3, rm4, rm5 & restore ~pre_2, ~pre_1, ~pre_0
        c.reclaim([rm3])
        if cm == "s":
            c.xor(rm3, ONE, bits7[1], bits7[0], sig[5], sig[6], a7)
        else:
            c.xor(rm3, bits7[1], bits7[0], sig[5], sig[6], a7)
        c.reclaim([rm4])
        c.xor(rm4, ONE, bits7[0], sig[6], a7)
        c.reclaim([rm5])
        if cm == "s":
            c.xor(rm5, ONE, sig[5], sig[6], a7)
        else:
            c.xor(rm5, sig[5], sig[6], a7)
        c.flip(tgt7)
        c.flip(neg7)
        for w in tgt7:
            c.xor(w, ONE, a7)

    c.install(pos78, undo_j7_j8)
    f78 = c.ops[pos78:]
    c.rows.append(["DIV1", tgt7, bits7, a7, len(c.free), len(c.free), c.toffolis_exp(f78), c.toffolis_exp(c.rev(f78))])

    # =========================================================================
    # Rows j = 9..13 (97.50 T, telescoping virtual r[-6] = D_5[sh-1] ^ s7!)
    # =========================================================================
    def _step_hyb(j, tgt, low=False):
        a = sig[j]
        bits = [d_bit(j, k) for k in range(-5, 14 - j)] + [None]
        neg = d_neg(j, range(-5, 14 - j))
        x, y = d_bit(j, -7), d_bit(j, -6)
        flip_xy = d_neg(j, (-7, -6))
        for w in tgt:
            c.xor(w, ONE, a)
        c.flip(neg)
        c.flip(flip_xy)
        c.xor(a, x, a7, one_q)
        if low:
            NW.game_add(c, [x] + bits, [y] + tgt, a, {}, len(c.free))
        else:
            plus(c, [x] + bits, [y] + tgt, a)
        c.xor(a, x, a7, one_q)
        c.xor(y, a, a7, one_q)
        c.flip(flip_xy)
        c.flip(neg)
        for w in tgt:
            c.xor(w, ONE, a)

    for j in range(9, 14):
        sig[j] = r[15 - j]
        _step_hyb(j, [r[k] for k in range(-5, 15 - j)])

    # =========================================================================
    # Tail Bundle j = 14..17 + restore_bundle (dc in {15, 16, 17})
    # =========================================================================
    bundle_start = len(c.ops)
    debts_tail = {}
    for j in range(14, 18):
        sig[j] = r[15 - j]
        a = sig[j]
        tgt = [r[k] for k in range(-5, 15 - j)]
        bits = [d_bit(j, k) for k in range(-5, 14 - j)] + [None]
        neg = d_neg(j, range(-5, 14 - j))  # empty for j >= 11!
        if j <= dc:
            x, y = d_bit(j, -7), d_bit(j, -6)
            flip_xy = d_neg(j, (-7, -6))  # empty for j >= 13!
            for w in tgt:
                c.xor(w, ONE, a)
            c.flip(neg)
            c.flip(flip_xy)
            c.xor(a, x, a7, one_q)
            debts_tail[j] = NW.fwd(c, [x] + bits, [y] + tgt, a)
            c.xor(a, x, a7, one_q)
            c.xor(y, a, a7, one_q)
            c.flip(flip_xy)
            c.flip(neg)
            for w in tgt:
                c.xor(w, ONE, a)
        else:
            # Drop virtual r[-6]: direct 0-T cin = d_bit(j, -6)!
            cin = d_bit(j, -6)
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
        # Directly initialize r[-5], r[-4] to exact post-j=7 values (1.00 T total vs skip's 2.00 T!)
        #   cm='s'  : rm5_post7 = s4^s6
        #             rm4_post7 = s3^s4^s5^s6 ^ (s4^s5)*(s6^s7)
        #   cm='1ms': rm5_post7 = s4^s5^s6^s7
        #             rm4_post7 = s3^s4^s6^s7 ^ (s4^s7)*(s5^s6)
        if cm == "s":
            c.xor(r[-5], sig[4], sig[6])
            c.xor(r[-4], sig[3], sig[4], sig[5], sig[6])
            c.cx(sig[5], sig[4])
            c.cx(a7, sig[6])
            c.ccx(sig[4], sig[6], r[-4])
            c.cx(a7, sig[6])
            c.cx(sig[5], sig[4])
        else:
            c.xor(r[-5], sig[4], sig[5], sig[6], a7)
            c.xor(r[-4], sig[3], sig[4], sig[6], a7)
            c.cx(a7, sig[4])
            c.cx(sig[6], sig[5])
            c.ccx(sig[4], sig[5], r[-4])
            c.cx(sig[6], sig[5])
            c.cx(a7, sig[4])

        # Replay j = 8..13 on [r[-5], r[-4]] (6 rows * 2.0 T = 12.00 T)
        for j in range(8, 14):
            _step_hyb(j, [r[-5], r[-4]], True)

        # Reserve >= 2 free wires for j <= 16 when budget == 4 (Q=35) since L >= 2 needs C >= 2.
        budget = len(c.free)
        keep_virt = set()
        rem_slots = budget
        min_free_for_16 = 2 if budget <= 4 else 0
        # Keep virtual cb from highest j down, while ensuring j=16 has C >= 2 after j=17 frees!
        for j in (17, 16, 15, 14):
            if j <= dc:
                # Keeping cb_j uses 1 wire until after j finishes; at j=16, cb_17 is already freed!
                limit = 1 if j == 17 else (min_free_for_16 if j <= 16 else 0)
                if rem_slots > limit or (budget >= 5):
                    keep_virt.add(j)
                    rem_slots -= 1
        keep_carry = set()
        for j in (17, 16, 15, 14):
            if rem_slots > 0 and (j in keep_virt or j > dc):
                if budget >= 5 or (j == 17 and rem_slots >= 1):
                    keep_carry.add(j)
                    rem_slots -= 1

        kept = {}
        for j in (14, 15, 16, 17):
            a = sig[j]
            bits = [d_bit(j, k) for k in range(-5, 14 - j)] + [None]
            low = [r[-5], r[-4]]
            for w in low:
                c.xor(w, ONE, a)
            if j <= dc:
                x, y = d_bit(j, -7), d_bit(j, -6)
                c.cx(x, y)
                c.xor(a, a7, one_q)
                cb = c.and_compute(a, y)
                c.xor(a, a7, one_q)
                c.cx(x, y)
                c.cx(x, cb)
            else:
                cb = d_bit(j, -6)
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
            if j <= dc and j not in keep_virt:
                x, y = d_bit(j, -7), d_bit(j, -6)
                c.cx(x, cb)
                c.cx(x, y)
                c.xor(a, a7, one_q)
                c.and_erase(a, y, cb)
                c.xor(a, a7, one_q)
                c.cx(x, y)
                cb = None
            for w in low:
                c.xor(w, ONE, a)
            kept[j] = (cb, carry)

        c.z(r[-5], b0)
        c.z(r[-4], b1)
        for j in (17, 16, 15, 14):
            a = sig[j]
            bits = [d_bit(j, k) for k in range(-5, 14 - j)] + [None]
            cb, carry = kept[j]
            tgt = [r[k] for k in range(-5, 15 - j)]
            debts = debts_tail[j]
            virtual = int(j <= dc)
            for w in tgt:
                c.xor(w, ONE, a)
            if virtual and cb is None:
                x, y = d_bit(j, -7), d_bit(j, -6)
                c.cx(x, y)
                c.xor(a, a7, one_q)
                cb = c.and_compute(a, y)
                c.xor(a, a7, one_q)
                c.cx(x, y)
                c.cx(x, cb)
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
                x, y = d_bit(j, -7), d_bit(j, -6)
                c.cx(x, cb)
                c.cx(x, y)
                c.xor(a, a7, one_q)
                c.and_erase(a, y, cb)
                c.xor(a, a7, one_q)
                c.cx(x, y)
            for w in tgt:
                c.xor(w, ONE, a)

    c.install(bundle_start, restore_bundle)
    c.tag("DIV1_LOW")
    c.x(sig[1])
    return [sig[i] for i in range(18, 0, -1)]


def _self_test():
    """Verify bit-exact output, state restoration, and 0 sign errors on 6-seed random-HMR K.Sim,
    and report exact Tape(36) & Tape(35) audited Toffoli costs!"""
    import numpy as np
    import imodel as M

    def ref_div1_k5(Q, delta, cm="s", dc=17):
        F1 = 6; K_st = 5
        U = delta.astype(np.int64) << F1
        s = {1: (U < 0).astype(np.int64)}
        b_acc = np.zeros_like(Q)
        low = {1: 2, 2: 0, 3: 1, 4: 0, 5: -2}
        for j in range(1, K_st + 1):
            bj = 1 - s[j]; b_acc = (b_acc << 1) | bj; Bfull = (Q << j) | b_acc
            lsb_pos = 6 - 2 * j; p = low[j]; sh = p - lsb_pos
            T = ((Bfull >> sh) << (p + F1)) if sh >= 0 else (Bfull << (lsb_pos + F1))
            if j <= 2: T = T + ((1 + 2 * s[j]) << (2 * (2 - j) + F1)); cin = 0
            else: cin = (Bfull >> (sh - 1)) & 1 if sh >= 1 else 0
            ext = (((1 ^ s[4] ^ s[3]) << (F1 - 1)) + (1 << (F1 - 2))) if j == 5 else 0
            U = M._wrap(U + ext - (1 - 2 * s[j]) * (T + (cin << (p + F1))), 15 - j + F1)
            s[j + 1] = (U < 0).astype(np.int64)
        U = U + ((1 ^ s[5] ^ s[4]) << 3) + 7
        D_int = (Q << (K_st + 1)) | (b_acc << 1) | 1
        cur_F1 = F1
        for j in range(K_st + 1, 18):
            if dc < 17 and j == dc + 1:
                U = U >> 1
                cur_F1 = 5
            t = 5 - K_st - j
            if t >= -cur_F1: T = D_int << (t + cur_F1); cin = 0
            elif t == -cur_F1 - 1: T = D_int >> 1; cin = (1 - s[j]) if cm == "1ms" else s[j]
            else: sh = (-cur_F1) - t; T = D_int >> sh; cin = (D_int >> (sh - 1)) & 1
            U = M._wrap(U - (1 - 2 * s[j]) * (T + cin), 15 - j + cur_F1)
            s[j + 1] = (U < 0).astype(np.int64)
        D = (1 - s[1]) << 17
        for j in range(2, 19): D = D + (s[j] << (18 - j))
        return M._wrap(D, 18)

    rng = np.random.default_rng(123)
    xs = np.concatenate([np.arange(1, 513), rng.integers(513, 3133453, size=512)])
    _, _, qs, drs = M.norm_root(xs)

    for Q_tot in (36, 35):
        print(f"\n=== Tape({Q_tot}) DIV1_hyb(K=5, F1=6) Audit & 6-Seed K.Sim ===")
        for cm, dc in [("s", 17), ("s", 16), ("s", 15), ("1ms", 17), ("1ms", 15)]:
            c = Tape(Q_tot)
            c.tag("INIT")
            # Simulate DIV1 entry: 15 delta + 7 v + 4 F + 1 rare = 27 live wires (same as skip!)
            # Tape(Q_tot) already starts with 22 wires live (0..21); allocate 5 more -> 27 live!
            delta = list(range(15))
            v = list(range(15, 22))
            _extra = c.alloc(5)
            c.rare = _extra[-1]
            pos0 = len(c.ops)
            D_wires = div1_hyb_k5(c, delta, v, cm=cm, dc=dc)
            fwd_ops = c.ops[pos0:]
            c.free_([c.rare])
            rev_ops = c.rev(fwd_ops)
            c.reclaim([c.rare])
            # Measure on full fwd + Z-kickback-free mirror test!
            fc = c.toffolis_exp(fwd_ops)
            rc = c.toffolis_exp(rev_ops)
            ref_D = ref_div1_k5(qs, drs, cm=cm, dc=dc)
            v_val = qs - 128
            mm_D = 0
            err_rt = 0
            for sd in (42, 101, 202, 303, 404, 505):
                sim = K.Sim(len(xs), Q_tot, seed=sd)
                sim.set_word(range(15), drs & 0x7FFF)
                sim.set_word(range(15, 22), v_val)
                start_q = sim.q.copy()
                sim.run(fwd_ops)
                got_D = np.zeros(len(xs), dtype=np.int64)
                for bi, w in enumerate(D_wires):
                    got_D |= sim.q[w].astype(np.int64) << bi
                got_D = M._wrap(got_D, 18)
                mm_D += int(np.sum(got_D != ref_D))
                sim.run(rev_ops)
                err_rt += int(np.sum(sim.q != start_q)) + int(np.sum(sim.sign))
            print(f"  Q={Q_tot} cm={cm:3s} dc={dc} | peak={c.peak} fwd={fc:6.2f} rev={rc:6.2f} TOT={fc+rc:6.2f} T | "
                  f"mm_D={mm_D} err_rt(6seed)={err_rt}", flush=True)
            assert mm_D == 0 and err_rt == 0, f"FAILED Q={Q_tot} cm={cm} dc={dc}: mm_D={mm_D}, err_rt={err_rt}"


if __name__ == "__main__":
    _self_test()
