# SPDX-License-Identifier: Apache-2.0
# Optimized Q=35 m=6, F1=5, F2=1 Track A frontend suite (`architecture/o35_front_v2/`).
# Implements exact audited gate-level circuits for:
#   - DIV1_a14   (339.25 T, -6.50 T vs j6_1 345.75 T: j=15..18 all dm1, bundled j=15..18+retire)
#   - DIV1_a15   (342.75 T, -3.00 T vs j6_1 345.75 T: j=16..18 all dm1, bundled j=15..18+retire)
#   - DIV1_j61   (345.75 T, reference j6_1 S5b)
#   - DIV2_mux18 (238.50 T, -2.00 T vs o35_div2 240.50 T: j=19 dm1 cin=v[5])
#   - DIV2_mux17 (235.00 T / 236.00 T, -5.50 / -4.50 T vs 240.50 T: j=18,19 dm1)
#   - DIV2_dm1   (226.50 T, -14.00 T vs o35_div2 240.50 T: telescoping virtual u[-1], 0.00 T D2_LOW!)
# Complete 35-qubit U5 frontends (peak 35, 6 clean wires, drop-in wire-compatible with j61_front_opt.py):
#   - build_u5_front_a14_d2m18()  -> 753.25 T (-8.50 T vs 761.75 T; #1 L=6 OUT = 1,494.437 T, BUD = 162.706 T!)
#   - build_u5_front_a14_d2base() -> 755.25 T (-6.50 T vs 761.75 T; #2 L=6 OUT = 1,494.886 T, BUD = 162.256 T!)
#   - build_u5_front_j61_d2m17()  -> 756.00 T / 756.25 T (-5.50 T vs 761.75 T; L=6 OUT = 1,495.605 T!)
#   - build_u5_front_a15_d2base() -> 758.75 T (-3.00 T vs 761.75 T; L=7 OUT = 1,501.881 T, L=6 = 1,496.731 T!)
"""Optimized Q=35 Track A frontend suite (`DIV1_a14/a15`, `DIV2_mux18/mux17/dm1`, compressed `SCALE_rev`)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_ARCH = _HERE.parent
_COUNCIL = _ARCH / "council58"
_O35_DIV1 = _ARCH / "o35_div1"
_O35_DIV2 = _ARCH / "o35_div2"
_O35_CURVE = _ARCH / "o35_curve"
_SHORT = _ARCH / "neon58_short"
for _p in (_COUNCIL, _COUNCIL / "engine", _COUNCIL / "engine/vendor",
           _O35_DIV1, _O35_DIV2, _O35_CURVE, _SHORT):
    _s = str(_p)
    if _s not in sys.path:
        sys.path.insert(0, _s)

import core
from core import ONE, NW, plus, row
from stream import splice
from short_norm import norm_fwd_q35, norm_rev_q35
from div1_opt import game_add_opt, plus_opt, _maj_andc, _maj_ande, _maj_ccx
from div2_scale_opt import _emit_div2_j1_to_j14, _emit_div2_tail_bundled
from front import _compute_s_carry, _erase_s_carry
from j61_front_opt import build_div1_j61, _emit_scale_compressed_masks

# Verified exact compressed SCALE_rev masks on 26 signals `p[0..19] + v[0..5]` (all 255 k >= 7 inputs):
SCALE_MASKS = {
    "a14_d2m18": dict(
        Q1=(36869350, 62629577, 96793137),
        Q2=(82069617, 104756889, 50596465, 17631927, 277883),
        LO=(100962764, 184111),
    ),
    "a14_d2base": dict(
        Q1=(82039783, 58375289, 75469465),
        Q2=(71793903, 81234583, 19045782, 91913264, 4574367),
        LO=(16170835, 2422719),
    ),
    "j61_d2m17": dict(
        Q1=(98683470, 16544585, 123785297),
        Q2=(5451976, 30818150, 80400430, 81502975, 76081),
        LO=(55525468, 71413036),
    ),
    "a15_d2base": dict(
        Q1=(75216927, 109462985, 24813905),
        Q2=(72869441, 29901217, 15390382, 99567611, 1174833),
        LO=(56555531, 1814409),
    ),
}


def build_div1_v2(c=None, retire=True, adapt_upto=14):
    """Optimized drop-in m=6, F1=5 DIV1 with j6_1 rounding and `adapt(s7)` up to `adapt_upto` in {14, 15, 16}.
      - adapt_upto=16: exact j6_1 S5b (345.75 T with retire=True, 6 clean wires, peak 35)
      - adapt_upto=15: a15 (j=16..18 dm1, bundled j=15..18+retire -> 342.75 T, -3.00 T!)
      - adapt_upto=14: a14 (j=15..18 dm1, bundled j=15..18+retire -> 339.25 T, -6.50 T!)
    """
    if adapt_upto == 16:
        return build_div1_j61(c=c, retire=retire)
    assert adapt_upto in (14, 15), f"Unsupported adapt_upto={adapt_upto}"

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

    def replay_step_adapt(j, low):
        a = sig[j]
        src = [dig(j, -5), dig(j, -4)]
        neg = [dig(j, k) for k in (-5, -4) if k < 8 - j]
        for w in low:
            c.xor(w, ONE, a)
        c.flip(neg)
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
        c.flip(neg)
        for w in low:
            c.xor(w, ONE, a)

    # --- Rows j = 1..5 (50.00 fwd + 50.50 rev = 100.50 T) ---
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

    # --- Row j = 6 (j6_1: 11.00 fwd + 10.50 rev = 21.50 T) ---
    a6 = sig[6] = r[10]
    s5, s4, s3 = sig[5], sig[4], sig[3]
    start6 = len(c.ops)
    r[-1] = c.alloc()[0]
    r[-2] = c.alloc()[0]
    rm1, rm2 = r[-1], r[-2]

    c.x(s4); c.x(s5)
    _maj_andc(c, s4, a6, s5, dst=rm1)
    c.x(s5); c.x(s4)
    c.x(s3); c.cx(s5, s4); c.cx(a6, s4)
    w2_6 = _maj_andc(c, s3, s4, rm1)
    c.cx(a6, s4); c.cx(s5, s4); c.x(s3)
    c.xor(rm1, s3, s4, s5)
    c.xor(rm2, ONE, s4, s5)
    tgt6_hi = [r[i] for i in range(0, 10)]
    src6_hi = [dig(6, k) for k in range(0, 9)] + [None]
    neg6_hi = [dig(6, k) for k in range(0, 2)]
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
        c.xor(rm2, ONE, s4, s5)
        c.free_([rm2])
        c.xor(rm1, s3, s4, s5)
        c.x(s3); c.cx(s5, s4); c.cx(a6, s4)
        w2_r = _maj_andc(c, s3, s4, rm1)
        c.cx(a6, s4); c.cx(s5, s4); c.x(s3)
        c.z(w2_r, d6_c2)
        for w in tgt6_hi:
            c.xor(w, ONE, a6)
        c.flip(neg6_hi); c.flip(tgt6_hi)
        game_add_opt(c, src6_hi, tgt6_hi, w2_r, d6, len(c.free))
        c.flip(tgt6_hi); c.flip(neg6_hi)
        for w in tgt6_hi:
            c.xor(w, ONE, a6)
        c.x(s3); c.cx(s5, s4); c.cx(a6, s4)
        _maj_ande(c, s3, s4, rm1, w2_r)
        c.cx(a6, s4); c.cx(s5, s4); c.x(s3)
        c.x(s4); c.x(s5)
        _maj_ande(c, s4, a6, s5, rm1)
        c.x(s5); c.x(s4)

    c.install(start6, undo_j6)

    # --- Bundled Rows j = 7 and j = 8 (j6_1: 24.00 fwd + 23.50 rev = 47.50 T) ---
    a7 = sig[7] = r[9]
    a8 = sig[8] = r[8]
    start78 = len(c.ops)
    r[-3] = c.alloc()[0]
    r[-4] = c.alloc()[0]
    rm3, rm4 = r[-3], r[-4]
    c.xor(rm4, s5, a7)
    c.xor(rm3, s4, s5, a6, a7)
    c.xor(rm2, ONE, s4, s5)
    c.x(s4); c.cx(a7, s4); c.cx(a6, s5)
    c.and_compute(s4, s5, rm2)
    c.cx(a6, s5); c.cx(a7, s4); c.x(s4)
    c.cx(a7, rm2)
    c.x(s3); c.cx(s5, s4); c.cx(a7, s4)
    w3_7 = _maj_andc(c, s3, s4, rm2)
    c.cx(a7, s4); c.cx(s5, s4); c.x(s3)
    c.xor(rm2, s3, s4, s5)
    tgt7_hi = [r[i] for i in range(-1, 9)]
    src7_hi = [dig(7, k) for k in range(-1, 8)] + [None]
    neg7_hi = [dig(7, k) for k in range(-1, 1)]
    for w in tgt7_hi:
        c.xor(w, ONE, a7)
    c.flip(neg7_hi)
    d7 = NW.fwd(c, src7_hi, tgt7_hi, w3_7)
    d7_c3 = c.hmr(w3_7)
    c.free_([w3_7])
    c.flip(neg7_hi)
    for w in tgt7_hi:
        c.xor(w, ONE, a7)

    r[-5] = c.alloc()[0]
    rm5 = r[-5]
    c.cx(a7, a6); c.cx(a7, a8)
    c.and_compute(a6, a8, rm5)
    c.cx(a7, a8); c.cx(a7, a6)
    c.xor(rm4, s5, a7)
    c.cx(s5, a6); c.cx(s5, a8); c.cx(rm5, a8)
    c.and_compute(a6, a8, rm4)
    c.cx(rm5, a8); c.cx(s5, a8); c.cx(s5, a6)
    c.xor(rm4, ONE, s5)
    c.xor(rm3, s4, s5, a6, a7)
    c.x(s4); c.x(a8); c.cx(s5, a8); c.cx(a7, a8)
    _maj_andc(c, s4, a8, rm4, dst=rm3)
    c.cx(a7, a8); c.cx(s5, a8); c.x(a8); c.x(s4)
    c.x(s3); c.x(a8); c.cx(s4, a8); c.cx(s5, a8); c.cx(a6, a8); c.cx(a7, a8)
    w3_8 = _maj_andc(c, s3, a8, rm3)
    c.cx(a7, a8); c.cx(a6, a8); c.cx(s5, a8); c.cx(s4, a8); c.x(a8); c.x(s3)
    c.xor(rm3, ONE, s3, s4, s5, a6, a7)
    c.xor(rm4, ONE, s4, s5, a7)
    c.xor(rm5, s5, a6)
    tgt8_hi = [r[i] for i in range(-2, 8)]
    src8_hi = [dig(8, k) for k in range(-2, 7)] + [None]
    neg8_hi = [dig(8, k) for k in range(-2, 0)]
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
        c.xor(rm5, s5, a6)
        c.xor(rm4, ONE, s4, s5, a7)
        c.xor(rm3, ONE, s3, s4, s5, a6, a7)
        c.x(s3); c.x(a8); c.cx(s4, a8); c.cx(s5, a8); c.cx(a6, a8); c.cx(a7, a8)
        wc3_8 = _maj_andc(c, s3, a8, rm3)
        c.cx(a7, a8); c.cx(a6, a8); c.cx(s5, a8); c.cx(s4, a8); c.x(a8); c.x(s3)
        c.z(wc3_8, d8_c3)
        c.xor(rm4, ONE, s5)
        c.cx(s5, a6); c.cx(s5, a8); c.cx(rm5, a8)
        c.and_erase(a6, a8, rm4)
        c.cx(rm5, a8); c.cx(s5, a8); c.cx(s5, a6)
        for w in tgt8_hi:
            c.xor(w, ONE, a8)
        c.flip(neg8_hi); c.flip(tgt8_hi)
        game_add_opt(c, src8_hi, tgt8_hi, wc3_8, d8, len(c.free))
        c.flip(tgt8_hi); c.flip(neg8_hi)
        for w in tgt8_hi:
            c.xor(w, ONE, a8)
        c.x(s3); c.x(a8); c.cx(s4, a8); c.cx(s5, a8); c.cx(a6, a8); c.cx(a7, a8)
        _maj_ande(c, s3, a8, rm3, wc3_8)
        c.cx(a7, a8); c.cx(a6, a8); c.cx(s5, a8); c.cx(s4, a8); c.x(a8); c.x(s3)
        m2 = c.hmr(rm3)
        c.free_([rm3])
        c.neg(m2); c.z(s4, m2)
        for u_w, wv in ((s4, a6), (s4, a7), (s4, rm5), (s5, a6), (s5, a7), (s5, rm5)):
            c.cz(u_w, wv, m2)
        c.cx(s4, s5); c.cx(s4, a6); c.cx(s4, a8); c.cx(rm5, a8)
        c.ccz(s5, a6, a8, m2)
        c.cx(rm5, a8); c.cx(s4, a8); c.cx(s4, a6); c.cx(s4, s5)
        c.cx(a7, a6); c.cx(a7, a8)
        c.and_erase(a6, a8, rm5)
        c.cx(a7, a8); c.cx(a7, a6)

        c.xor(rm2, s3, s4, s5)
        c.x(s3); c.cx(s5, s4); c.cx(a7, s4)
        wc3_7 = _maj_andc(c, s3, s4, rm2)
        c.cx(a7, s4); c.cx(s5, s4); c.x(s3)
        c.z(wc3_7, d7_c3)
        for w in tgt7_hi:
            c.xor(w, ONE, a7)
        c.flip(neg7_hi); c.flip(tgt7_hi)
        game_add_opt(c, src7_hi, tgt7_hi, wc3_7, d7, len(c.free))
        c.flip(tgt7_hi); c.flip(neg7_hi)
        for w in tgt7_hi:
            c.xor(w, ONE, a7)
        c.x(s3); c.cx(s5, s4); c.cx(a7, s4)
        _maj_ande(c, s3, s4, rm2, wc3_7)
        c.cx(a7, s4); c.cx(s5, s4); c.x(s3)
        c.cx(a7, rm2)
        c.x(s4); c.cx(a7, s4); c.cx(a6, s5)
        c.and_erase(s4, s5, rm2, free=False)
        c.cx(a6, s5); c.cx(a7, s4); c.x(s4)
        c.xor(rm2, ONE, s4, s5)

    c.install(start78, undo_j78)

    # --- Rows j = 9..14 (unbundled adapt(s7)), or 9..18 if retire=False ---
    j_split = 15 if retire else 19
    for j in range(9, j_split):
        a = sig[j] = r[16 - j]
        tgt = [r[i] for i in range(-5, 16 - j)]
        src = [dig(j, k) for k in range(-5, 15 - j)] + [None]
        for w in tgt:
            c.xor(w, ONE, a)
        neg = [dig(j, k) for k in range(-5, 8 - j)]
        c.flip(neg)
        if j <= adapt_upto:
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

    # --- Bundled tail j = 15..18 + retire (free=4 at entry!) ---
    bundle_start = len(c.ops)

    # Forward j = 15 (dm1 if adapt_upto==14, adapt if adapt_upto==15)
    a15 = sig[15] = r[1]
    tgt15 = [r[i] for i in range(-5, 1)]
    src15 = [dig(15, k) for k in range(-5, 0)] + [None]
    for w in tgt15:
        c.xor(w, ONE, a15)
    if adapt_upto == 14:
        cin15 = dig(15, -6)  # v[1]
        d15 = NW.fwd(c, src15, tgt15, cin15)
    else:
        x15, y15 = dig(15, -7), dig(15, -6)  # v[0], v[1]
        c.xor(a15, x15, sig[7])
        d15 = NW.fwd(c, [x15] + src15, [y15] + tgt15, a15)
        c.xor(a15, x15, sig[7])
        c.xor(y15, a15, sig[7])
    for w in tgt15:
        c.xor(w, ONE, a15)

    # Forward j = 16 (dm1!)
    a16 = sig[16] = r[0]
    tgt16 = [r[i] for i in range(-5, 0)]
    src16 = [dig(16, k) for k in range(-5, -1)] + [None]
    cin16 = dig(16, -6)  # v[2]
    for w in tgt16:
        c.xor(w, ONE, a16)
    d16 = NW.fwd(c, src16, tgt16, cin16)
    for w in tgt16:
        c.xor(w, ONE, a16)

    # Forward j = 17 (dm1!)
    a17 = sig[17] = r[-1]
    tgt17 = [r[i] for i in range(-5, -1)]
    src17 = [dig(17, k) for k in range(-5, -2)] + [None]
    cin17 = dig(17, -6)  # v[3]
    for w in tgt17:
        c.xor(w, ONE, a17)
    d17 = NW.fwd(c, src17, tgt17, cin17)
    for w in tgt17:
        c.xor(w, ONE, a17)

    # Forward j = 18 (dm1 no-update self-inverse, 0 debts)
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
        # 1) Exact 2-AND j6_1 R^(9) synthesis
        s4_, s5_, s6_, s7_, s8_ = sig[4], sig[5], sig[6], sig[7], sig[8]
        c.cx(s7_, s6_); c.cx(s7_, s8_)
        c.and_compute(s6_, s8_, rm5)
        c.cx(s7_, s8_); c.cx(s7_, s6_)
        c.cx(s5_, s6_); c.cx(s5_, s8_); c.cx(rm5, s8_)
        c.ccx(s6_, s8_, rm4)
        c.cx(rm5, s8_); c.cx(s5_, s8_); c.cx(s5_, s6_)
        c.xor(rm4, s4_, s7_)
        c.xor(rm5, s5_, s6_)

        # 2) Replay j = 9..14 on [rm5, rm4] (12.0 T)
        for j in range(9, 15):
            replay_step_adapt(j, [rm5, rm4])

        # 3) Replay j = 15 keeping 1 wire (w_c1_15 for a14, or w_cb15 for a15; free: 4 -> 3)
        for w in (rm5, rm4):
            c.xor(w, ONE, a15)
        if adapt_upto == 14:
            w15 = _maj_andc(c, src15[0], rm5, cin15)
            c.xor(rm5, src15[0], cin15)
            c.xor(rm4, src15[1], w15)
        else:
            c.cx(sig[7], a15); c.cx(x15, y15)
            w15 = c.and_compute(a15, y15)
            c.cx(x15, y15); c.cx(sig[7], a15); c.cx(x15, w15)
            _maj_ccx(c, src15[0], rm5, w15, rm4)
            c.xor(rm4, src15[1])
            c.xor(rm5, src15[0], w15)
        for w in (rm5, rm4):
            c.xor(w, ONE, a15)

        # 4) Replay j = 16 (dm1) keeping w_c1_16 (1.0 T, free: 3 -> 2)
        for w in (rm5, rm4):
            c.xor(w, ONE, a16)
        w_c1_16 = _maj_andc(c, src16[0], rm5, cin16)
        c.xor(rm5, src16[0], cin16)
        c.xor(rm4, src16[1], w_c1_16)
        for w in (rm5, rm4):
            c.xor(w, ONE, a16)

        # 5) Replay j = 17 (dm1) keeping w_c1_17 (1.0 T, free: 2 -> 1)
        for w in (rm5, rm4):
            c.xor(w, ONE, a17)
        w_c1_17 = _maj_andc(c, src17[0], rm5, cin17)
        c.xor(rm5, src17[0], cin17)
        c.xor(rm4, src17[1], w_c1_17)
        for w in (rm5, rm4):
            c.xor(w, ONE, a17)

        # 6) Pay m0, m1 + self-inverse no-update j = 18 (2.0 T, uses the 1 free wire)
        c.z(rm5, m0); c.z(rm4, m1)
        emit_j18_noupd()

        # 7) Undo j = 17 consuming w_c1_17 (2.0 T, free: 1 -> 2)
        for w in tgt17:
            c.xor(w, ONE, a17)
        c.z(w_c1_17, d17[1])
        upper17 = tgt17[1:]
        c.flip(upper17)
        game_add_opt(c, src17[1:], upper17, w_c1_17, {k - 1: m for k, m in d17.items() if k > 1}, len(c.free))
        c.flip(upper17)
        c.xor(rm5, src17[0], cin17)
        _maj_ande(c, src17[0], rm5, cin17, w_c1_17)
        for w in tgt17:
            c.xor(w, ONE, a17)

        # 8) Undo j = 16 consuming w_c1_16 (3.0 T, L=2, C=2 -> 0 ghosts!, free: 2 -> 3)
        for w in tgt16:
            c.xor(w, ONE, a16)
        c.z(w_c1_16, d16[1])
        upper16 = tgt16[1:]
        c.flip(upper16)
        game_add_opt(c, src16[1:], upper16, w_c1_16, {k - 1: m for k, m in d16.items() if k > 1}, len(c.free))
        c.flip(upper16)
        c.xor(rm5, src16[0], cin16)
        _maj_ande(c, src16[0], rm5, cin16, w_c1_16)
        for w in tgt16:
            c.xor(w, ONE, a16)

        # 9) Undo j = 15 consuming w15 (free: 3 -> 4)
        for w in tgt15:
            c.xor(w, ONE, a15)
        if adapt_upto == 14:
            # L=3, C=3 -> 0 ghosts -> 4.00 T!
            c.z(w15, d15[1])
            upper15 = tgt15[1:]
            c.flip(upper15)
            game_add_opt(c, src15[1:], upper15, w15, {k - 1: m for k, m in d15.items() if k > 1}, len(c.free))
            c.flip(upper15)
            c.xor(rm5, src15[0], cin15)
            _maj_ande(c, src15[0], rm5, cin15, w15)
        else:
            # a15: w15 = cb15, L=4, C=3 -> game_add_opt(4, 3) = 5.50 T!
            c.z(w15, d15[1])
            c.flip(tgt15)
            game_add_opt(c, src15, tgt15, w15, {k - 1: m for k, m in d15.items() if k > 1}, len(c.free))
            c.flip(tgt15)
            c.cx(x15, w15); c.cx(sig[7], a15); c.cx(x15, y15)
            c.and_erase(a15, y15, w15)
            c.cx(x15, y15); c.cx(sig[7], a15)
        for w in tgt15:
            c.xor(w, ONE, a15)

    c.install(bundle_start, restore_tail_bundle)
    c.x(sig[1])
    return c, [r[i] for i in range(-3, 16)], []


def _emit_div2_tail_mux18(c, u, div, v):
    """Bundled DIV2 tail for `mux_upto=18`: identical j=15..18 + D2_LOW to o35_div2,
    but j=19 uses `cin = v[5]` directly (no h19 mux -> 1.0 fwd + 1.0 rev = 2.00 T vs 4.00 T, exact -2.00 T!)."""
    keep_count = min(len(c.free) - 1, 4)
    first_bundled = 19 - keep_count
    keep_js = list(range(18, first_bundled - 1, -1))

    for j in range(15, first_bundled):
        sh = 11 - j; s = u[20 - j]; win = [u[i] for i in range(-1, 20 - j)]
        sub = div[-1 - sh:]; a, b = div[-1 - 2 - sh], div[-1 - 1 - sh]
        for w_i in win: c.xor(w_i, ONE, s)
        c.xor(s, a); plus(c, [a] + sub, [b] + win, s); c.xor(s, a); c.cx(s, b)
        for w_i in win: c.xor(w_i, ONE, s)

    bundle_start = len(c.ops)
    debts2 = {}
    for j in range(first_bundled, 19):
        sh = 11 - j; s = u[20 - j]; win = [u[i] for i in range(-1, 20 - j)]
        sub = div[-1 - sh:]; a, b = div[-1 - 2 - sh], div[-1 - 1 - sh]
        for w_i in win: c.xor(w_i, ONE, s)
        c.xor(s, a); debts2[j] = NW.fwd(c, [a] + sub, [b] + win, s); c.xor(s, a); c.cx(s, b)
        for w_i in win: c.xor(w_i, ONE, s)

    # j = 19 (dm1): cin = div[6] = v[5] directly -> 1 CCX (1.00 T fwd + 1.00 T rev = 2.00 T, -2.00 T!)
    s19 = u[1]; x19, y19 = u[-1], u[0]; b19 = div[6]

    def do_j19_dm1():
        c.xor(x19, ONE, s19)
        c.xor(y19, x19, b19)
        c.ccx(x19, b19, y19)
        c.xor(x19, ONE, s19)

    do_j19_dm1()
    b_um1 = c.hmr(u[-1])

    def restore_div2():
        c.reclaim([u[-1]])
        c.xor(u[-1], u[7], v[0])
        kept = {}
        for j in (14, 15, 16, 17, 18):
            pos = j - 12; a, b = div[pos - 2], div[pos - 1]; sj = u[20 - j]
            if j in keep_js:
                c.xor(b, a); wj = c.and_compute(sj, b); c.xor(b, a); c.xor(wj, a)
                c.xor(u[-1], wj, div[pos]); kept[j] = wj
            else:
                c.xor(u[-1], a, div[pos]); c.xor(b, a); c.ccx(sj, b, u[-1]); c.xor(b, a)
        c.z(u[-1], b_um1)
        do_j19_dm1()
        for j in keep_js:
            sh = 11 - j; s = u[20 - j]; win = [u[i] for i in range(-1, 20 - j)]
            sub = div[-1 - sh:]; a, b = div[-1 - 2 - sh], div[-1 - 1 - sh]
            wj = kept[j]; d_j = debts2[j]
            for w_i in win: c.xor(w_i, ONE, s)
            c.flip(win)
            if 1 in d_j: c.z(wj, d_j[1])
            NW.game_add(c, sub, win, wj, {k - 1: m for k, m in d_j.items() if k > 1}, len(c.free))
            c.flip(win)
            for w_i in win: c.xor(w_i, ONE, s)
            c.xor(wj, a); c.xor(b, a); c.and_erase(s, b, wj); c.xor(b, a)

    c.install(bundle_start, restore_div2, spares=c.free + [u[-1]])
    c.free_([u[-1]])


def _emit_div2_tail_mux17(c, u, div, v, bundle_j15=False):
    """Bundled DIV2 tail for `mux_upto=17`: j=18 and j=19 both use `dm1` (exact -4.50 T to -5.50 T!).
      - j=19 dm1: cin = v[5] (2.00 T vs 4.00 T -> -2.00 T)
      - j=18 dm1: cin = v[4] (4.00 T vs 6.50 T -> -2.50 T, affine D2_LOW replay = 0.00 T!)
      - If bundle_j15=False: keep_js=[17, 16] (C>=2 at j=17, C>=3 at j=16 -> 0 ghosts on j=16..18!)
      - If bundle_j15=True:  keep_js=[17, 16, 15] (tests whether bundling j=15 saves an extra -1.00 T!)
    """
    first_bundled = 15 if bundle_j15 else 16
    keep_js = [17, 16, 15] if bundle_j15 else [17, 16]

    for j in range(15, first_bundled):
        sh = 11 - j; s = u[20 - j]; win = [u[i] for i in range(-1, 20 - j)]
        sub = div[-1 - sh:]; a, b = div[-1 - 2 - sh], div[-1 - 1 - sh]
        for w_i in win: c.xor(w_i, ONE, s)
        c.xor(s, a); plus(c, [a] + sub, [b] + win, s); c.xor(s, a); c.cx(s, b)
        for w_i in win: c.xor(w_i, ONE, s)

    bundle_start = len(c.ops)
    debts2 = {}
    for j in range(first_bundled, 18):
        sh = 11 - j; s = u[20 - j]; win = [u[i] for i in range(-1, 20 - j)]
        sub = div[-1 - sh:]; a, b = div[-1 - 2 - sh], div[-1 - 1 - sh]
        for w_i in win: c.xor(w_i, ONE, s)
        c.xor(s, a); debts2[j] = NW.fwd(c, [a] + sub, [b] + win, s); c.xor(s, a); c.cx(s, b)
        for w_i in win: c.xor(w_i, ONE, s)

    # j = 18 (dm1): cin = div[5] = v[4], win18 = [u[-1], u[0], u[1]], sub18 = [v[5], ONE]
    s18 = u[2]; win18 = [u[-1], u[0], u[1]]; sub18 = div[6:]  # [v[5], ONE]
    cin18 = div[5]  # v[4]
    for w_i in win18: c.xor(w_i, ONE, s18)
    d18 = NW.fwd(c, sub18, win18, cin18)
    for w_i in win18: c.xor(w_i, ONE, s18)

    # j = 19 (dm1): cin = div[6] = v[5]
    s19 = u[1]; x19, y19 = u[-1], u[0]; b19 = div[6]

    def do_j19_dm1():
        c.xor(x19, ONE, s19)
        c.xor(y19, x19, b19)
        c.ccx(x19, b19, y19)
        c.xor(x19, ONE, s19)

    do_j19_dm1()
    b_um1 = c.hmr(u[-1])

    def restore_div2():
        c.reclaim([u[-1]])
        c.xor(u[-1], u[7], v[0])
        kept = {}
        for j in (14, 15, 16, 17):
            pos = j - 12; a, b = div[pos - 2], div[pos - 1]; sj = u[20 - j]
            if j in keep_js:
                c.xor(b, a); wj = c.and_compute(sj, b); c.xor(b, a); c.xor(wj, a)
                c.xor(u[-1], wj, div[pos]); kept[j] = wj
            else:
                c.xor(u[-1], a, div[pos]); c.xor(b, a); c.ccx(sj, b, u[-1]); c.xor(b, a)
        # j = 18 replay on u[-1] is PURE AFFINE (0.00 T!): u[-1] ^= v[4] ^ v[5]
        c.xor(u[-1], cin18, sub18[0])
        c.z(u[-1], b_um1)
        do_j19_dm1()
        # Reverse j = 18 (L=1, C>=1 -> 0 ghosts -> 2.00 T!)
        for w_i in win18: c.xor(w_i, ONE, s18)
        c.flip(win18)
        NW.game_add(c, sub18, win18, cin18, d18, len(c.free))
        c.flip(win18)
        for w_i in win18: c.xor(w_i, ONE, s18)
        # Reverse j = 17, 16 (, 15)
        for j in keep_js:
            sh = 11 - j; s = u[20 - j]; win = [u[i] for i in range(-1, 20 - j)]
            sub = div[-1 - sh:]; a, b = div[-1 - 2 - sh], div[-1 - 1 - sh]
            wj = kept[j]; d_j = debts2[j]
            for w_i in win: c.xor(w_i, ONE, s)
            c.flip(win)
            if 1 in d_j: c.z(wj, d_j[1])
            NW.game_add(c, sub, win, wj, {k - 1: m for k, m in d_j.items() if k > 1}, len(c.free))
            c.flip(win)
            for w_i in win: c.xor(w_i, ONE, s)
            c.xor(wj, a); c.xor(b, a); c.and_erase(s, b, wj); c.xor(b, a)

    c.install(bundle_start, restore_div2, spares=c.free + [u[-1]])
    c.free_([u[-1]])


def emit_div2_dm1_clean(c, d, v, *, j12_mode="s", j13_mode="v0", ext_inv=False):
    """Telescoping-wire-elimination DIV2_dm1 (226.50 T EXACT, -14.00 T vs o35_div2's 240.50 T!):
      - j=1..13: 184.50 T (identical to o35_div2; supports j12 in {'s','1ms'}, j13 in {'v0','s','1ms'})
      - j=14..19: ZERO physical u[-1] wire allocated! ZERO D2_LOW (0.00 T)!
        By telescoping wire elimination, before every j in 14..19:
          u[-1]_before_j == ext_const ^ u[7] ^ v[j-14]
        so carry out of virtual u[-1] into u[0] in frame (1^sj) is:
          c_out(j) = div[j-13] ^ ((1 ^ ext_const ^ sj ^ u[7]) & (div[j-12] ^ div[j-13]))  (1 AND!)
        j=14..18 cost 12 + 10 + 8 + 6 + 4 = 40.00 T (0 ghosts, free=5 -> 4 during every row!);
        j=19 costs 1 CCX = 1.00 fwd + 1.00 rev = 2.00 T! Total = 184.50 + 42.00 = 226.50 T!
    Returns `p` (20 wires, LSB first, with p[:-1] flipped ready for SCALE).
    """
    c.tag("DIV2")
    sign = c.alloc()[0]
    c.cx(d[-1], sign)
    u = dict(enumerate(list(d) + [sign]))
    div = [ONE] + list(v) + [ONE]  # [1, v0, v1, v2, v3, v4, v5, 1]

    # --- j = 1: undo_first (7.00 + 6.00 = 13.00 T) ---
    s1 = u[19]; win1 = [u[i] for i in range(10, 19)]
    for z in win1: c.xor(z, ONE, s1)
    pos1 = len(c.ops)
    debts1 = NW.fwd(c, div, win1, None)

    def undo_first(win=win1, debts=debts1, div=div):
        top = win[-1]; bit = c.hmr(top); c.free_([top])
        low = win[:-1]; c.flip(low); c.x(low[0])
        cw = {1: ("w", low[0], 1)}
        for i in range(1, 8):
            NW._xor_src(c, div[i], low[i]); NW._xor_lit(c, cw[i], low[i])
            if i < 7:
                p_w = _compute_s_carry(c, NW, div[i], low[i], cw[i], debts.get(i + 1))
                cw[i + 1] = ("w", p_w, 0)
        t7 = cw[7][1]; c.x(t7); c.cz(t7, low[7], bit); c.x(t7)
        for i in (6, 5, 4, 3, 2, 1):
            _erase_s_carry(c, NW, div[i], low[i], cw[i], cw[i + 1][1])
        c.flip(low); c.reclaim([top]); c.x(top)

    c.install(pos1, undo_first)
    for z in win1: c.xor(z, ONE, s1)

    # --- j = 2..13 (171.50 T) ---
    for j in range(2, 14):
        sh = 11 - j; lo = sh if sh >= 0 else 0
        s = u[20 - j]; win = [u[i] for i in range(lo, 20 - j)]; sub = div[lo - sh:]
        if j <= 11:
            row(c, s, sub, win, None)
        elif j == 12:
            if j12_mode == "s":
                row(c, s, sub, win, s)
            else:
                for z in win: c.xor(z, ONE, s)
                c.x(s); plus(c, sub, win, s); c.x(s)
                for z in win: c.xor(z, ONE, s)
        else:  # j == 13
            if j13_mode == "v0":
                row(c, s, sub, win, div[1])
            elif j13_mode == "s":
                row(c, s, sub, win, s)
            else:
                for z in win: c.xor(z, ONE, s)
                c.x(s); plus(c, sub, win, s); c.x(s)
                for z in win: c.xor(z, ONE, s)

    # --- j = 14..18 (virtual u[-1], 0 D2_LOW, 12+10+8+6+4 = 40.00 T!) ---
    u7 = u[7]

    def _compute_cout(sj, c_in, a_lo, w_dst=None):
        # w = c_in ^ ((1 ^ ext_inv ^ sj ^ u7) & (a_lo ^ c_in))
        # Note: a_lo is in v[1..5] (never ONE for j<=18), c_in is in v[0..4], sj is u[20-j] != u7!
        c.cx(u7, sj)
        if not ext_inv:
            c.x(sj)
        c.cx(c_in, a_lo)
        w = c.and_compute(sj, a_lo, w_dst)
        c.cx(c_in, a_lo)
        if not ext_inv:
            c.x(sj)
        c.cx(u7, sj)
        c.cx(c_in, w)
        return w

    def _erase_cout(sj, c_in, a_lo, w):
        c.cx(c_in, w)
        c.cx(u7, sj)
        if not ext_inv:
            c.x(sj)
        c.cx(c_in, a_lo)
        c.and_erase(sj, a_lo, w)
        c.cx(c_in, a_lo)
        if not ext_inv:
            c.x(sj)
        c.cx(u7, sj)

    for j in range(14, 19):
        sj = u[20 - j]
        tgt = [u[i] for i in range(0, 20 - j)]       # 6, 5, 4, 3, 2 wires
        c_in = div[j - 13]                           # v[0], v[1], v[2], v[3], v[4]
        a_lo = div[j - 12]                           # v[1], v[2], v[3], v[4], v[5]
        src_hi = div[j - 11:] + [None]               # [v[2]..ONE, None], ..., [ONE, None]
        pos_j = len(c.ops)
        w_c = _compute_cout(sj, c_in, a_lo)
        for z in tgt: c.xor(z, ONE, sj)
        dj = NW.fwd(c, src_hi, tgt, w_c)
        for z in tgt: c.xor(z, ONE, sj)
        _erase_cout(sj, c_in, a_lo, w_c)

        def undo_dm1_row(sj=sj, tgt=tgt, c_in=c_in, a_lo=a_lo, src_hi=src_hi, dj=dj):
            wr = _compute_cout(sj, c_in, a_lo)
            for z in tgt: c.xor(z, ONE, sj)
            c.flip(tgt)
            NW.game_add(c, src_hi, tgt, wr, dj, len(c.free))
            c.flip(tgt)
            for z in tgt: c.xor(z, ONE, sj)
            _erase_cout(sj, c_in, a_lo, wr)

        c.install(pos_j, undo_dm1_row)

    # --- j = 19 (virtual u[-1], 1-bit update on u[0] -> 1 CCX = 1.00 + 1.00 = 2.00 T!) ---
    # u[0] ^= c_out(19) = v[5] ^ ((1 ^ ext_inv ^ s19 ^ u7) & (1 ^ v[5]))
    s19 = u[1]; v5 = div[6]
    c.cx(v5, u[0])
    c.cx(u7, s19)
    if not ext_inv:
        c.x(s19)
    c.x(v5)
    c.ccx(s19, v5, u[0])
    c.x(v5)
    if not ext_inv:
        c.x(s19)
    c.cx(u7, s19)

    p = [u[i] for i in range(20)]
    c.flip(p[:-1])
    return p


def _build_u5_front_common(adapt_upto, div2_mode, mask_key, *, bundle_j15=False):
    """Build complete Q=35 U5 frontend (peak 35, 6 clean wires, drop-in for j61_front_opt.py)."""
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
    c.reclaim([24]); c.swap(24, 25); c.swap(25, 29); c.free_([29])
    k_wires = [22, 23, 24, 25]

    c.tag("ROOT")
    core.root.st_root(c, x, 6)

    c.tag("CENTRE")
    target = x[6:16]; qs = x[16:22]; cw = qs[0]
    cp = c.alloc()[0]; c.cx(cw, cp)
    core.A.frame(c, cw, target); c.flip(qs)
    core.plus(c, [ONE, cp] + qs + [ONE], target)
    c.flip(qs); core.A.frame(c, cw, target); c.cx(cw, cp); c.free_([cp]); c.flip(qs)

    c, d_wires, left = build_div1_v2(c, retire=True, adapt_upto=adapt_upto)
    assert left == [] and len(d_wires) == 19 and len(c.free) == 6
    v_wires = list(range(16, 22))

    if div2_mode == "base":
        u, div = _emit_div2_j1_to_j14(c, d_wires, v_wires)
        _emit_div2_tail_bundled(c, u, div, v_wires)
        p_wires = [u[i] for i in range(20)]; c.flip(p_wires[:-1])
    elif div2_mode == "mux18":
        u, div = _emit_div2_j1_to_j14(c, d_wires, v_wires)
        _emit_div2_tail_mux18(c, u, div, v_wires)
        p_wires = [u[i] for i in range(20)]; c.flip(p_wires[:-1])
    elif div2_mode == "mux17":
        u, div = _emit_div2_j1_to_j14(c, d_wires, v_wires)
        _emit_div2_tail_mux17(c, u, div, v_wires, bundle_j15=bundle_j15)
        p_wires = [u[i] for i in range(20)]; c.flip(p_wires[:-1])
    else:
        raise ValueError(div2_mode)

    m = SCALE_MASKS[mask_key]
    k_sat = _emit_scale_compressed_masks(c, p_wires, v_wires, k_wires, m["Q1"], m["Q2"], m["LO"], tag_scale="SCALE")
    assert len(c.free) == 6 and c.peak == 35 and set(c.free).isdisjoint(p_wires + v_wires + k_sat)
    return c, p_wires, v_wires, k_sat


def build_u5_front_a14_d2m18():
    """#1 L=6 Champion Frontend: 753.25 T (-8.50 T vs j6_1, -56.25 T vs council58), peak 35, 6 clean wires."""
    return _build_u5_front_common(14, "mux18", "a14_d2m18")


def build_u5_front_a14_d2base():
    """#2 L=6 Champion Frontend: 755.25 T (-6.50 T vs j6_1), peak 35, 6 clean wires."""
    return _build_u5_front_common(14, "base", "a14_d2base")


def build_u5_front_j61_d2m17(bundle_j15=False):
    """#3 L=6 Champion Frontend (pure DIV2_mux17): 757.25 T (-4.50 T vs j6_1), peak 35, 6 clean wires."""
    return _build_u5_front_common(16, "mux17", "j61_d2m17", bundle_j15=bundle_j15)


def build_u5_front_a15_d2base():
    """#4 L=6 / L=7 Frontend: 758.75 T (-3.00 T vs j6_1), peak 35, 6 clean wires."""
    return _build_u5_front_common(15, "base", "a15_d2base")
