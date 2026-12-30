# SPDX-License-Identifier: Apache-2.0
# Optimized drop-in Q=35 m=6, F1=5, F2=1 j6_1 frontend (architecture/o35_curve/).
# Combines j6_1 DIV1 rounding (cin=1 at j=6, cin=s7 at j=7) with S5b DIV1 optimizations
# (345.75 T vs 353.75 T o35_div1 / 381.00 T council58) and o35_div2 DIV2+SCALE (251.00 T)
# -> complete 35-qubit U5 frontend at 761.75 T (-47.75 T vs council58's 809.50 T)!
"""Drop-in Q=35 j6_1 optimized frontend (`NORM_U5 + ROOT + CENTRE + DIV1_j61_S5b + DIV2_opt + SCALE_opt`).

Exports:
  - `build_div1_j61(c=None, retire=False)`:
      Wire-compatible drop-in for `short_div1.build` / `o35_div1/div1_opt.build`.
      * retire=True : 158.00 fwd + 187.75 rev = 345.75 T (6 clean wires, peak 35).
      * retire=False: 158.00 fwd + 171.75 rev = 329.75 T (4 clean wires + [r[-5], r[-4]]).
  - `div2_scale_j61_clean(c, d, v, k)`:
      Wire-compatible drop-in for `o35_div2/div2_scale_opt.div2_scale_clean` using
      j6_1's verified compressed SCALE_rev masks (240.50 T DIV2+D2_LOW + 10.50 T SCALE = 251.00 T).
  - `build_u5_front_j61()`:
      Complete 35-qubit U5 frontend at 761.75 T, peak 35, 6 clean wires, exact match to `p_j6_1.npy`.
"""
from __future__ import annotations

import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_COUNCIL = _HERE.parent / "council58"
_O35_DIV1 = _HERE.parent / "o35_div1"
_O35_DIV2 = _HERE.parent / "o35_div2"
_SHORT = _HERE.parent / "neon58_short"
for _p in (_COUNCIL, _COUNCIL / "engine", _COUNCIL / "engine/vendor", _O35_DIV1, _O35_DIV2, _SHORT):
    _s = str(_p)
    if _s not in sys.path:
        sys.path.insert(0, _s)

import core
from stream import splice
from short_norm import norm_fwd_q35, norm_rev_q35
from div1_opt import game_add_opt, plus_opt, _maj_andc, _maj_ande, _maj_ccx
from div2_scale_opt import (
    _emit_div2_j1_to_j14,
    _emit_div2_tail_bundled,
    _and_erase_wire_affine,
)
from scale import (
    _xor_mask,
    _and_affine_pair,
    _and_wire_affine,
    _z_mask,
    _cz_affine_pair,
    _ccz_affine_triple,
)

ONE = core.ONE
NW = core.NW

# Verified exact compressed SCALE_rev masks on 26 signals `p[0..19] + v[0..5]`
# for j6_1 (`p_j6_1.npy`, all 255 k >= 7 inputs x = 1..255):
#   Q1 = L0_1 ^ (A_1 & B_1)                     (rank 1: 63/63 k>=8, 50/192 k=7 surv)
#   Q2 = L0 ^ (w & (L1 ^ (La & Lb)))            (2.5-T stump; Q1 & Q2 == [k >= 8] on all 255)
#   L1_lo & L2_lo == [k == 9] on all 63 k >= 8 inputs!
J61_SCALE_Q1 = (40650918, 130752624, 9440689)
J61_SCALE_Q2_STUMP = (22114342, 44362991, 79147249, 93628168, 11303807)
J61_SCALE_LO_PAIR = (40489650, 57804076)


def build_div1_j61(c=None, retire=False):
    """Optimized drop-in m=6, F1=5 DIV1 with j6_1 rounding + S5b techniques (Q=35).

    Key j6_1 algebraic advantages over baseline S5b (353.75 T -> 345.75 T, -8.00 T):
      - j=6 (11.00 + 10.50 = 21.50 T, -1.50 T vs S5b):
          cin = ~s5 (0 ANDs), r[-2]_a6 = 1^s4^s5 (affine -> freed in 0 T before j=6 rev -> C=7!),
          c1(j=6) computed directly on r[-1], L=8 C=7 -> 9.50 T + 1.00 T (w2).
      - j=7 (11.00 + 11.00 = 22.00 T, -4.00 T vs S5b):
          cin = s7 (0 ANDs), c1(j=7) = s7 (0 ANDs!), r[-4]_a7 = s5^s7 and r[-3]_a7 = s4^s5^s6^s7
          are BOTH pure affine (0 ANDs!), c2(j=7) computed directly on r[-2], L=8 C=6 -> 10.00 T + 1.00 T.
      - j=8 (13.00 + 12.50 = 25.50 T, -2.50 T vs S5b):
          pre-j=8 r[-4], r[-3] are pure affine -> c1(j=8) written directly on r[-4] and c2(j=8)
          directly on r[-3]; in bundled j=7+8 reverse, r[-4] is erased before upper adder (L=8 C=4 -> 11.00 T),
          w_c3 is and_erased in 0 T via live r[-3], and r[-3]=c2(j=8) is erased via 1 CCZ using live r[-5]=w1 (0.50 T).
      - j=16..18 + retire (10.00 + 26.00 = 36.00 T):
          S5b bundled tail + no-update j=18 + exact 2-AND j6_1 R^(9) synthesis!
    """
    if c is None:
        c = core.Tape(35)
        c.reclaim(range(22, 26))
    c.tag("D1")
    r = dict(enumerate(range(16)))
    v = list(range(16, 22))
    sig = {}

    def dig(j, k):
        if k == 14 - j:
            return ONE
        t = k + j - 8
        return v[t] if t >= 0 else sig.get(-t)

    def replay_step(j, low):
        a = sig[j]
        src = [dig(j, -5), dig(j, -4)]
        neg = [dig(j, k) for k in (-5, -4) if k < 8 - j]
        for w in low:
            c.xor(w, ONE, a)
        c.flip(neg)
        if j <= 16:
            x, y = dig(j, -7), dig(j, -6)
            flip = [dig(j, k) for k in (-7, -6) if k + j < 8]
            c.flip(flip)
            ref = sig[7]
            one = ONE if ref in flip else None
            c.xor(a, ref, one)
            c.cx(x, y)
            cb = c.and_compute(a, y)
            c.cx(x, y)
            c.xor(a, ref, one)
            c.cx(x, cb)
            _maj_ccx(c, src[0], low[0], cb, low[1])
            c.xor(low[1], src[1])
            c.xor(low[0], src[0], cb)
            c.cx(x, cb)
            c.xor(a, ref, one)
            c.cx(x, y)
            c.and_erase(a, y, cb)
            c.cx(x, y)
            c.xor(a, ref, one)
            c.flip(flip)
        else:
            cin = dig(j, -6)
            _maj_ccx(c, src[0], low[0], cin, low[1])
            c.xor(low[1], src[1])
            c.xor(low[0], src[0], cin)
        c.flip(neg)
        for w in low:
            c.xor(w, ONE, a)

    # -----------------------------------------------------------------
    # Rows j = 1..5 (50.00 fwd + 50.50 rev = 100.50 T)
    # -----------------------------------------------------------------
    for j in range(1, 6):
        a = sig[j] = r[16 - j]
        pos = {4: 1, 5: 0}.get(j, max(-5, 6 - 2 * j))
        tgt = [r[i] for i in range(pos, 16 - j)]
        src = [dig(j, k) for k in range(pos, 15 - j)] + [None]
        for w in tgt:
            c.xor(w, ONE, a)
        if j <= 3:
            src[:3] = [ONE, -1, -2]
            neg = [t for t in src if isinstance(t, int) and t >= 0 and t in sig.values()]
            c.flip(neg)
            start = len(c.ops)
            blk = len(c.blocks)
            plus_opt(c, src, tgt)
            def emit(slot, w):
                if slot == -2:
                    c.x(w)
            assert c.ops[start][0] == "BBEG"
            c.ops[start + 1 : -1] = splice(c, c.ops[start + 1 : -1], {-1, -2}, a, emit)
            c.blocks[blk] = splice(c, c.blocks[blk], {-1, -2}, a, emit)
            c.flip(neg)
        else:
            neg = [dig(j, k) for k in range(pos, 8 - j)]
            cin = dig(j, pos - 1)
            c.flip(neg + [cin])
            plus_opt(c, src, tgt, cin)
            c.flip(neg + [cin])
        for w in tgt:
            c.xor(w, ONE, a)

    # -----------------------------------------------------------------
    # Row j = 6 for j6_1 (11.00 fwd + 10.50 rev = 21.50 T!)
    # -----------------------------------------------------------------
    a6 = sig[6] = r[10]
    s5, s4, s3 = sig[5], sig[4], sig[3]
    start6 = len(c.ops)
    r[-1] = c.alloc()[0]
    r[-2] = c.alloc()[0]
    rm1, rm2 = r[-1], r[-2]

    # 1) rm1 = c1(j=6) = MAJ(~s4, s6, ~s5) (1.0 T)
    c.x(s4); c.x(s5)
    _maj_andc(c, s4, a6, s5, dst=rm1)
    c.x(s5); c.x(s4)
    # 2) w2 = c2(j=6) = MAJ(~s3, s4^s5^s6, rm1) (1.0 T)
    c.x(s3); c.cx(s5, s4); c.cx(a6, s4)
    w2_6 = _maj_andc(c, s3, s4, rm1)
    c.cx(a6, s4); c.cx(s5, s4); c.x(s3)
    # 3) Finalize rm1 = s3^s4^s5^c1(j=6) and rm2 = 1^s4^s5 (0.0 T)
    c.xor(rm1, s3, s4, s5)
    c.xor(rm2, ONE, s4, s5)
    # 4) Upper adder r[0..9] (n=10, L=8) with cin = w2_6 (9.0 T)
    tgt6_hi = [r[i] for i in range(0, 10)]
    src6_hi = [dig(6, k) for k in range(0, 9)] + [None]
    neg6_hi = [dig(6, k) for k in range(0, 2)]  # sig[2], sig[1]
    for w in tgt6_hi:
        c.xor(w, ONE, a6)
    c.flip(neg6_hi)
    d6 = NW.fwd(c, src6_hi, tgt6_hi, w2_6)
    d6_c2 = c.hmr(w2_6)
    c.free_([w2_6])
    c.flip(neg6_hi)
    for w in tgt6_hi:
        c.xor(w, ONE, a6)

    def undo_j6():
        # Entry: rm1, rm2 live (free=7). Exit: rm1, rm2 freed (free=9).
        # Free affine rm2 immediately -> free=8!
        c.xor(rm2, ONE, s4, s5)
        c.free_([rm2])
        # rm1 -> c1(j=6), compute w2_6 (1.0 T, free=7)
        c.xor(rm1, s3, s4, s5)
        c.x(s3); c.cx(s5, s4); c.cx(a6, s4)
        w2_r = _maj_andc(c, s3, s4, rm1)
        c.cx(a6, s4); c.cx(s5, s4); c.x(s3)
        c.z(w2_r, d6_c2)
        # Upper reverse r[0..9] (L=8, C=7 -> 9.50 T)
        for w in tgt6_hi:
            c.xor(w, ONE, a6)
        c.flip(neg6_hi); c.flip(tgt6_hi)
        game_add_opt(c, src6_hi, tgt6_hi, w2_r, d6, len(c.free))
        c.flip(tgt6_hi); c.flip(neg6_hi)
        for w in tgt6_hi:
            c.xor(w, ONE, a6)
        # Erase w2_r (0 T) and rm1 (0 T, free=9)
        c.x(s3); c.cx(s5, s4); c.cx(a6, s4)
        _maj_ande(c, s3, s4, rm1, w2_r)
        c.cx(a6, s4); c.cx(s5, s4); c.x(s3)
        c.x(s4); c.x(s5)
        _maj_ande(c, s4, a6, s5, rm1)
        c.x(s5); c.x(s4)

    c.install(start6, undo_j6)

    # -----------------------------------------------------------------
    # Bundled Rows j = 7 and j = 8 for j6_1 (24.00 fwd + 23.50 rev = 47.50 T!)
    # -----------------------------------------------------------------
    a7 = sig[7] = r[9]
    a8 = sig[8] = r[8]
    start78 = len(c.ops)

    # --- Forward j = 7 (11.00 T) ---
    r[-3] = c.alloc()[0]
    r[-4] = c.alloc()[0]
    rm3, rm4 = r[-3], r[-4]
    # Pure affine r[-4]_a7 = s5^s7, r[-3]_a7 = s4^s5^s6^s7 (0.0 T)
    c.xor(rm4, s5, a7)
    c.xor(rm3, s4, s5, a6, a7)
    # Erase rm2 = 1^s4^s5 to clean 0, write c2(j=7) = s7 ^ ((1^s4^s7) & (s5^s6)) directly onto rm2 (1.0 T)
    c.xor(rm2, ONE, s4, s5)
    c.x(s4); c.cx(a7, s4); c.cx(a6, s5)
    c.and_compute(s4, s5, rm2)
    c.cx(a6, s5); c.cx(a7, s4); c.x(s4)
    c.cx(a7, rm2)
    # Compute w3_7 = c3(j=7) = MAJ(~s3, s4^s5^s7, rm2) (1.0 T)
    c.x(s3); c.cx(s5, s4); c.cx(a7, s4)
    w3_7 = _maj_andc(c, s3, s4, rm2)
    c.cx(a7, s4); c.cx(s5, s4); c.x(s3)
    # Finalize rm2 = s3^s4^s5^c2(j=7) (0.0 T)
    c.xor(rm2, s3, s4, s5)
    # Upper adder r[-1..8] (n=10, L=8) with cin = w3_7 (9.0 T)
    tgt7_hi = [r[i] for i in range(-1, 9)]
    src7_hi = [dig(7, k) for k in range(-1, 8)] + [None]
    neg7_hi = [dig(7, k) for k in range(-1, 1)]  # sig[2], sig[1]
    for w in tgt7_hi:
        c.xor(w, ONE, a7)
    c.flip(neg7_hi)
    d7 = NW.fwd(c, src7_hi, tgt7_hi, w3_7)
    d7_c3 = c.hmr(w3_7)
    c.free_([w3_7])
    c.flip(neg7_hi)
    for w in tgt7_hi:
        c.xor(w, ONE, a7)

    # --- Forward j = 8 (13.00 T) ---
    r[-5] = c.alloc()[0]
    rm5 = r[-5]
    # 1) rm5 = w1 = (s6^s7) & (s7^s8) (1.0 T)
    c.cx(a7, a6); c.cx(a7, a8)
    c.and_compute(a6, a8, rm5)
    c.cx(a7, a8); c.cx(a7, a6)
    # 2) Erase rm4 = s5^s7 to clean 0, write c1(j=8) = (1^s5) ^ ((s5^s6) & (s5^s8^w1)) onto rm4 (1.0 T)
    c.xor(rm4, s5, a7)
    c.cx(s5, a6); c.cx(s5, a8); c.cx(rm5, a8)
    c.and_compute(a6, a8, rm4)
    c.cx(rm5, a8); c.cx(s5, a8); c.cx(s5, a6)
    c.xor(rm4, ONE, s5)
    # 3) Erase rm3 = s4^s5^s6^s7 to clean 0, write c2(j=8) = MAJ(~s4, 1^s5^s7^s8, rm4) onto rm3 (1.0 T)
    c.xor(rm3, s4, s5, a6, a7)
    c.x(s4); c.x(a8); c.cx(s5, a8); c.cx(a7, a8)
    _maj_andc(c, s4, a8, rm4, dst=rm3)
    c.cx(a7, a8); c.cx(s5, a8); c.x(a8); c.x(s4)
    # 4) Compute w3_8 = c3(j=8) = MAJ(~s3, 1^s4^s5^s6^s7^s8, rm3) (1.0 T)
    c.x(s3); c.x(a8); c.cx(s4, a8); c.cx(s5, a8); c.cx(a6, a8); c.cx(a7, a8)
    w3_8 = _maj_andc(c, s3, a8, rm3)
    c.cx(a7, a8); c.cx(a6, a8); c.cx(s5, a8); c.cx(s4, a8); c.x(a8); c.x(s3)
    # 5) Finalize rm3, rm4, rm5 (0.0 T)
    c.xor(rm3, ONE, s3, s4, s5, a6, a7)
    c.xor(rm4, ONE, s4, s5, a7)
    c.xor(rm5, s5, a6)
    # 6) Upper adder r[-2..7] (n=10, L=8) with cin = w3_8 (9.0 T)
    tgt8_hi = [r[i] for i in range(-2, 8)]
    src8_hi = [dig(8, k) for k in range(-2, 7)] + [None]
    neg8_hi = [dig(8, k) for k in range(-2, 0)]  # sig[2], sig[1]
    for w in tgt8_hi:
        c.xor(w, ONE, a8)
    c.flip(neg8_hi)
    d8 = NW.fwd(c, src8_hi, tgt8_hi, w3_8)
    d8_c3 = c.hmr(w3_8)
    c.free_([w3_8])
    c.flip(neg8_hi)
    for w in tgt8_hi:
        c.xor(w, ONE, a8)

    def undo_j78():
        # Entry: free=4, rm5/rm4/rm3/rm2/rm1 live. Exit: free=7, rm5/rm4/rm3 freed!
        # --- Reverse j = 8 (12.50 T) ---
        c.xor(rm5, s5, a6)                   # rm5 = w1
        c.xor(rm4, ONE, s4, s5, a7)          # rm4 = c1(j=8)
        c.xor(rm3, ONE, s3, s4, s5, a6, a7)  # rm3 = c2(j=8)
        # Compute w3_8 = c3(j=8) (1.0 T, free=3), pay d8_c3
        c.x(s3); c.x(a8); c.cx(s4, a8); c.cx(s5, a8); c.cx(a6, a8); c.cx(a7, a8)
        wc3_8 = _maj_andc(c, s3, a8, rm3)
        c.cx(a7, a8); c.cx(a6, a8); c.cx(s5, a8); c.cx(s4, a8); c.x(a8); c.x(s3)
        c.z(wc3_8, d8_c3)
        # Erase & free rm4 = c1(j=8) using live rm5 = w1 (0.0 T, free=4!)
        c.xor(rm4, ONE, s5)
        c.cx(s5, a6); c.cx(s5, a8); c.cx(rm5, a8)
        c.and_erase(a6, a8, rm4)
        c.cx(rm5, a8); c.cx(s5, a8); c.cx(s5, a6)
        # Reverse upper r[-2..7] (L=8, C=4 -> 11.00 T)
        for w in tgt8_hi:
            c.xor(w, ONE, a8)
        c.flip(neg8_hi); c.flip(tgt8_hi)
        game_add_opt(c, src8_hi, tgt8_hi, wc3_8, d8, len(c.free))
        c.flip(tgt8_hi); c.flip(neg8_hi)
        for w in tgt8_hi:
            c.xor(w, ONE, a8)
        # Erase & free wc3_8 using live rm3 = c2(j=8) (0.0 T, free=5)
        c.x(s3); c.x(a8); c.cx(s4, a8); c.cx(s5, a8); c.cx(a6, a8); c.cx(a7, a8)
        _maj_ande(c, s3, a8, rm3, wc3_8)
        c.cx(a7, a8); c.cx(a6, a8); c.cx(s5, a8); c.cx(s4, a8); c.x(a8); c.x(s3)
        # Erase & free rm3 = c2(j=8) via HMR + 1 CCZ using live rm5 = w1 (0.50 T, free=6):
        # c2(j=8) = (s4^s5)&(s4^s6)&(s4^s8^w1) ^ 1 ^ s4 ^ s4*s6 ^ s4*s7 ^ s4*w1 ^ s5*s6 ^ s5*s7 ^ s5*w1
        m2 = c.hmr(rm3)
        c.free_([rm3])
        c.neg(m2); c.z(s4, m2)
        for u, wv in ((s4, a6), (s4, a7), (s4, rm5), (s5, a6), (s5, a7), (s5, rm5)):
            c.cz(u, wv, m2)
        c.cx(s4, s5); c.cx(s4, a6); c.cx(s4, a8); c.cx(rm5, a8)
        c.ccz(s5, a6, a8, m2)
        c.cx(rm5, a8); c.cx(s4, a8); c.cx(s4, a6); c.cx(s4, s5)
        # Erase & free rm5 = w1 (0.0 T, free=7!)
        c.cx(a7, a6); c.cx(a7, a8)
        c.and_erase(a6, a8, rm5)
        c.cx(a7, a8); c.cx(a7, a6)

        # --- Reverse j = 7 (11.00 T, entry free=7!) ---
        c.xor(rm2, s3, s4, s5)  # rm2 = c2(j=7)
        c.x(s3); c.cx(s5, s4); c.cx(a7, s4)
        wc3_7 = _maj_andc(c, s3, s4, rm2)  # (1.0 T, free=6)
        c.cx(a7, s4); c.cx(s5, s4); c.x(s3)
        c.z(wc3_7, d7_c3)
        # Reverse upper r[-1..8] (L=8, C=6 -> 10.00 T)
        for w in tgt7_hi:
            c.xor(w, ONE, a7)
        c.flip(neg7_hi); c.flip(tgt7_hi)
        game_add_opt(c, src7_hi, tgt7_hi, wc3_7, d7, len(c.free))
        c.flip(tgt7_hi); c.flip(neg7_hi)
        for w in tgt7_hi:
            c.xor(w, ONE, a7)
        # Erase & free wc3_7 (0.0 T, free=7)
        c.x(s3); c.cx(s5, s4); c.cx(a7, s4)
        _maj_ande(c, s3, s4, rm2, wc3_7)
        c.cx(a7, s4); c.cx(s5, s4); c.x(s3)
        # Erase rm2 = c2(j=7) in-place (free=False) and restore rm2 = 1^s4^s5 (0.0 T)
        c.cx(a7, rm2)
        c.x(s4); c.cx(a7, s4); c.cx(a6, s5)
        c.and_erase(s4, s5, rm2, free=False)
        c.cx(a6, s5); c.cx(a7, s4); c.x(s4)
        c.xor(rm2, ONE, s4, s5)

    c.install(start78, undo_j78)

    # -----------------------------------------------------------------
    # Rows j = 9..15 (or 9..18 if retire=False)
    # -----------------------------------------------------------------
    j_split = 16 if retire else 19
    for j in range(9, j_split):
        a = sig[j] = r[16 - j]
        tgt = [r[i] for i in range(-5, 16 - j)]
        src = [dig(j, k) for k in range(-5, 15 - j)] + [None]
        for w in tgt:
            c.xor(w, ONE, a)
        neg = [dig(j, k) for k in range(-5, 8 - j)]
        c.flip(neg)
        if j <= 16:
            x, y = dig(j, -7), dig(j, -6)
            flip = [dig(j, k) for k in (-7, -6) if k + j < 8]
            c.flip(flip)
            ref = sig[7]; one = ONE if ref in flip else None
            c.xor(a, x, ref, one)
            plus_opt(c, [x] + src, [y] + tgt, a)
            c.xor(a, x, ref, one)
            c.xor(y, a, ref, one)
            c.flip(flip)
        else:
            plus_opt(c, src, tgt, dig(j, -6))
        c.flip(neg)
        for w in tgt:
            c.xor(w, ONE, a)

    left = [r[-5], r[-4]]
    if not retire:
        c.x(sig[1])
        return c, [r[i] for i in range(-3, 16)], left

    # -----------------------------------------------------------------
    # Bundled tail j = 16..18 + retire (S5b with exact 2-AND j6_1 R^(9)!)
    # -----------------------------------------------------------------
    bundle_start = len(c.ops)

    # Forward j=16
    a16 = sig[16] = r[0]
    tgt16 = [r[i] for i in range(-5, 0)]
    src16 = [dig(16, k) for k in range(-5, -1)] + [None]
    x16, y16 = dig(16, -7), dig(16, -6)
    for w in tgt16:
        c.xor(w, ONE, a16)
    c.xor(a16, x16, sig[7])
    d16 = NW.fwd(c, [x16] + src16, [y16] + tgt16, a16)
    c.xor(a16, x16, sig[7])
    c.xor(y16, a16, sig[7])
    for w in tgt16:
        c.xor(w, ONE, a16)

    # Forward j=17
    a17 = sig[17] = r[-1]
    tgt17 = [r[i] for i in range(-5, -1)]
    src17 = [dig(17, k) for k in range(-5, -2)] + [None]
    cin17 = dig(17, -6)
    for w in tgt17:
        c.xor(w, ONE, a17)
    d17 = NW.fwd(c, src17, tgt17, cin17)
    for w in tgt17:
        c.xor(w, ONE, a17)

    # Forward j=18 (no-update self-inverse, 0 debts)
    a18 = sig[18] = r[-2]
    tgt18 = [r[i] for i in range(-5, -2)]

    def emit_j18_noupd():
        for w in tgt18:
            c.xor(w, ONE, a18)
        t18 = _maj_andc(c, v[5], r[-5], v[4])
        c.x(r[-4]); c.x(t18); c.ccx(r[-4], t18, r[-3]); c.x(t18); c.x(r[-4]); c.x(r[-3])
        _maj_ande(c, v[5], r[-5], v[4], t18)
        for w in tgt18:
            c.xor(w, ONE, a18)

    emit_j18_noupd()
    m0 = c.hmr(r[-5])
    m1 = c.hmr(r[-4])
    c.free_(left)

    def restore_tail_bundle():
        c.reclaim(left)
        # 1) Exact 2-AND j6_1 R^(9) synthesis (0 extra wires, 0 HMRs):
        #    w1 = (s6^s7)&(s7^s8), rm4 = (s4^s7) ^ ((s5^s6)&(s5^s8^w1)), rm5 = s5^s6^w1
        s4_, s5_, s6_, s7_, s8_ = sig[4], sig[5], sig[6], sig[7], sig[8]
        c.cx(s7_, s6_); c.cx(s7_, s8_)
        c.and_compute(s6_, s8_, rm5)
        c.cx(s7_, s8_); c.cx(s7_, s6_)
        c.cx(s5_, s6_); c.cx(s5_, s8_); c.cx(rm5, s8_)
        c.ccx(s6_, s8_, rm4)
        c.cx(rm5, s8_); c.cx(s5_, s8_); c.cx(s5_, s6_)
        c.xor(rm4, s4_, s7_)
        c.xor(rm5, s5_, s6_)

        # 2) Replay j = 9..15 on [rm5, rm4] (14.0 T)
        for j in range(9, 16):
            replay_step(j, [rm5, rm4])

        # 3) Replay j = 16 keeping cb16, c1_16 (2.0 T, free: 4 -> 2)
        for w in (rm5, rm4):
            c.xor(w, ONE, a16)
        c.cx(sig[7], a16); c.cx(x16, y16)
        w_cb16 = c.and_compute(a16, y16)
        c.cx(x16, y16); c.cx(sig[7], a16); c.cx(x16, w_cb16)
        w_c1_16 = _maj_andc(c, v[3], rm5, w_cb16)
        c.xor(rm5, v[3], w_cb16)
        c.xor(rm4, v[4], w_c1_16)
        for w in (rm5, rm4):
            c.xor(w, ONE, a16)

        # 4) Replay j = 17 keeping c1_17 (1.0 T, free: 2 -> 1)
        for w in (rm5, rm4):
            c.xor(w, ONE, a17)
        w_c1_17 = _maj_andc(c, v[4], rm5, v[3])
        c.xor(rm5, v[4], v[3])
        c.xor(rm4, v[5], w_c1_17)
        for w in (rm5, rm4):
            c.xor(w, ONE, a17)

        # 5) Pay m0, m1 + self-inverse no-update j=18 (2.0 T)
        c.z(rm5, m0); c.z(rm4, m1)
        emit_j18_noupd()

        # 6) Undo j = 17 consuming w_c1_17 (2.0 T, free: 1 -> 2)
        for w in tgt17:
            c.xor(w, ONE, a17)
        c.z(w_c1_17, d17[1])
        upper17 = [rm4, r[-3], r[-2]]
        c.flip(upper17)
        game_add_opt(c, [v[5], ONE, None], upper17, w_c1_17, {1: d17[2]}, len(c.free))
        c.flip(upper17)
        c.xor(rm5, v[4], v[3])
        _maj_ande(c, v[4], rm5, v[3], w_c1_17)
        for w in tgt17:
            c.xor(w, ONE, a17)

        # 7) Undo j = 16 consuming w_cb16, w_c1_16 (3.0 T, free: 2 -> 4)
        for w in tgt16:
            c.xor(w, ONE, a16)
        c.z(w_cb16, d16[1])
        c.z(w_c1_16, d16[2])
        upper16 = [rm4, r[-3], r[-2], r[-1]]
        c.flip(upper16)
        game_add_opt(c, [v[4], v[5], ONE, None], upper16, w_c1_16, {1: d16[3], 2: d16[4]}, len(c.free))
        c.flip(upper16)
        c.xor(rm5, v[3], w_cb16)
        _maj_ande(c, v[3], rm5, w_cb16, w_c1_16)
        c.cx(x16, w_cb16); c.cx(sig[7], a16); c.cx(x16, y16)
        c.and_erase(a16, y16, w_cb16)
        c.cx(x16, y16); c.cx(sig[7], a16)
        for w in tgt16:
            c.xor(w, ONE, a16)

    c.install(bundle_start, restore_tail_bundle)
    c.x(sig[1])
    return c, [r[i] for i in range(-3, 16)], []


def _emit_scale_compressed_masks(c, p, v, k, scale_q1, scale_q2_stump, scale_lo_pair, *, tag_scale="SCALE"):
    """Parameterized compressed SCALE (1.00 T fwd + 9.50 T rev = 10.50 T total at >=6 free wires)."""
    a, b, l, h = list(k)
    flags = [a, b, l]
    sigs = list(p) + list(v)

    c.tag(tag_scale)
    start = len(c.ops)
    t = c.and_compute(h, a)
    c.xor(p[0], h, t)
    c.cx(t, p[1])
    c.xor(a, h, t)
    c.cx(h, b)
    c.cx(h, l)
    mt = c.hmr(t)
    mh = c.hmr(h)

    qL0, qA, qB = scale_q1
    L0_b, w_m, L1_m, La_m, Lb_m = scale_q2_stump
    lo1_m, lo2_m = scale_lo_pair

    spares_rev = c.free + [t, h]
    assert len(spares_rev) >= 6, f"Need >=6 free wires for 9.50 T SCALE_rev, got {len(spares_rev)}"

    def recover():
        others = [w for w in c.free if w != h]
        c.free[:] = others[:-4] + [h] + others[-4:]
        t_ab = c.and_compute(a, b)          # pop 1 (1.0 T)
        e = c.and_compute(t_ab, l)          # pop 2 (1.0 T)
        z1 = c.alloc()[0]                   # pop 3
        _and_affine_pair(c, sigs, qA, qB, z1)  # (1.0 T)
        _xor_mask(c, sigs, qL0, z1)
        e1 = c.and_compute(e, z1)           # pop 4 (1.0 T)
        t1 = c.alloc()[0]                   # pop 5 -> wire `h`!
        assert t1 == h
        _and_affine_pair(c, sigs, La_m, Lb_m, t1)  # (1.0 T)
        _xor_mask(c, sigs, L1_m, t1)
        t0 = c.alloc()[0]                   # pop 6
        _and_wire_affine(c, sigs, t1, w_m, t0)     # (1.0 T)
        _xor_mask(c, sigs, L0_b, t0)
        m_t1 = c.hmr(t1)
        c.free_([t1])
        _z_mask(c, sigs, L1_m, m_t1)
        _cz_affine_pair(c, sigs, La_m, Lb_m, m_t1)
        c.reclaim([h])
        c.and_compute(e1, t0, h)            # (1.0 T) directly onto `h`!
        m_t0 = c.hmr(t0)
        c.free_([t0])
        _z_mask(c, sigs, L0_b, m_t0)
        _cz_affine_pair(c, sigs, w_m, L1_m, m_t0)
        _ccz_affine_triple(c, sigs, w_m, La_m, Lb_m, m_t0)  # (0.5 T)
        c.and_erase(e, z1, e1)              # (0.0 T)
        m_z1 = c.hmr(z1)
        c.free_([z1])
        _z_mask(c, sigs, qL0, m_z1)
        _cz_affine_pair(c, sigs, qA, qB, m_z1)
        c.and_erase(t_ab, l, e)             # (0.0 T)
        c.and_erase(a, b, t_ab)             # (0.0 T)

        wt = c.alloc()[0]
        _and_wire_affine(c, sigs, h, lo1_m, wt)     # (1.0 T)
        t_w = c.alloc()[0]
        _and_wire_affine(c, sigs, wt, lo2_m, t_w)   # (1.0 T)
        _and_erase_wire_affine(c, sigs, h, lo1_m, wt)

        c.z(h, mh)
        c.z(t_w, mt)
        c.xor(a, h, t_w)
        c.cx(h, b)
        c.cx(h, l)
        c.xor(p[0], h, t_w)
        c.cx(t_w, p[1])
        c.and_erase(h, a, t_w)

    c.install(start, recover, spares=spares_rev)
    c.free_([t, h])
    return flags


def div2_scale_j61_clean(c, d, v, k):
    """Drop-in m=6 F2=1 Q35 DIV2 + D2_LOW + SCALE for j6_1 (251.00 T, 6 clean wires)."""
    d = list(d); v = list(v); k = list(k)
    assert len(d) == 19 and len(v) == 6 and len(k) == 4
    used = set(d) | set(v) | set(k)
    assert len(used) == 29 and used.isdisjoint(c.free) and len(c.free) >= 6

    u, div = _emit_div2_j1_to_j14(c, d, v)
    _emit_div2_tail_bundled(c, u, div, v)

    p = [u[i] for i in range(20)]
    c.flip(p[:-1])

    flags = _emit_scale_compressed_masks(
        c, p, v, k, J61_SCALE_Q1, J61_SCALE_Q2_STUMP, J61_SCALE_LO_PAIR, tag_scale="SCALE"
    )
    assert set(c.free).isdisjoint(p + v + flags)
    return p, flags


def build_u5_front_j61():
    """Build complete Q=35 j6_1 optimized frontend:
       NORM(U5) + ROOT + CENTRE + DIV1_j61_S5b (345.75 T) + DIV2_opt + SCALE_opt (251.00 T) = 761.75 T!
    Returns `(c, p_wires, v_wires, k_sat_wires)`.
    """
    import json
    small = json.loads((_SHORT / "a1_champions_3133452.json").read_text())[0]["small_n"]
    c = core.Tape(35)
    x = list(range(22))
    c.tag("NORM")
    blk = c.begin_block()
    flags = norm_fwd_q35(c, x, small)
    c.end_block(blk)
    ops, pool, live = c.ops, c.free[:], c.live
    c.ops = []
    norm_rev_q35(c, x, flags, small, use_u5=True)
    c.blocks[blk] = c.ops
    c.ops, c.free, c.live = ops, pool, live
    assert flags == [22, 23, 25, 29]
    c.reclaim([24])
    c.swap(24, 25)
    c.swap(25, 29)
    c.free_([29])
    k_wires = [22, 23, 24, 25]

    c.tag("ROOT")
    core.root.st_root(c, x, 6)

    c.tag("CENTRE")
    target = x[6:16]
    qs = x[16:22]
    cw = qs[0]
    cp = c.alloc()[0]
    c.cx(cw, cp)
    core.A.frame(c, cw, target)
    c.flip(qs)
    core.plus(c, [ONE, cp] + qs + [ONE], target)
    c.flip(qs)
    core.A.frame(c, cw, target)
    c.cx(cw, cp)
    c.free_([cp])
    c.flip(qs)

    c, d_wires, left = build_div1_j61(c, retire=True)
    assert left == [] and len(d_wires) == 19 and len(c.free) == 6
    v_wires = list(range(16, 22))
    p_wires, k_sat = div2_scale_j61_clean(c, d_wires, v_wires, k_wires)
    assert len(c.free) == 6 and c.peak == 35
    return c, p_wires, v_wires, k_sat
