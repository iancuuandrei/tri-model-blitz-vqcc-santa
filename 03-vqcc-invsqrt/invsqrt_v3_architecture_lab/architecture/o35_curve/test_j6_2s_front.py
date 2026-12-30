# SPDX-License-Identifier: Apache-2.0
"""1. Gate-level Kickmix verification of DIV1 [j6_2s] and full clean U5 front [j6_2s].
2. Quartic-aware MILP synthesis of 2-piece (2..5 ANDs) and 0-AND Walsh cubics,
   including testing on UNCHANGED council58/p0.npy!
"""
import os, sys, json, time
for e in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[e] = "1"

from pathlib import Path
import numpy as np
import warnings
warnings.filterwarnings("ignore", message="Unrecognized options detected:")

HERE = Path(__file__).resolve().parent
COUNCIL = HERE.parent / "council58"
SHORT = HERE.parent / "neon58_short"
sys.path.insert(0, str(COUNCIL))
sys.path.insert(0, str(COUNCIL / "engine"))
sys.path.insert(0, str(SHORT))

import core
from stream import splice
from short_norm import norm_fwd_q35, norm_rev_q35
from gate_level_verify import emit_tapered_odd_div
from centre_bound import bits, combinations
from logic import factors, plain
from class_opt import one_product
from prefix import solve
from scale import and3, unand3
from exception import offset
import explore_short as E
import full_domain_verify as FD
import test_tapered_a0 as A0
from screen_v3_comprehensive import div1_param
from screen_v2 import z_bits

SPECS = json.loads((SHORT / "a1_champions_3133452.json").read_text())

def build_div1_j6_2s(c=None, retire=False, adapt_j17=False):
    """Gate-level m=6, F1=5 DIV1 with cin=2*s6 at j=6 (j6_mode='2s')!
    From exact truth tables (check_div1_j6_gates.py):
      - j=6 carry into pos=-2 (weight 8) = s6 = a (ZERO ANDs!)
      - pre-j=7 bits (-4, -3): r[-4] = 0, r[-3] = s5 ^ s6 (PURE AFFINE!)
      - j=7 carry into pos=-4 (weight 2) = 1 - s6 = ~sig[6] (ZERO ANDs!)
      - post-j=7 bit -5: r[-5] = 1 ^ s6 ^ s7 (PURE AFFINE!)
      - post-j=7 bit -4: r[-4]_pre=0, in frame a: 1^a; src[-4]=~sig[5]; cin=~sig[6];
        sum = (1^a)^(~s5)^(~s6) -> unframe (^1^a): s5 ^ s6 (PURE AFFINE, ZERO ANDs!)
    """
    if c is None:
        c = core.Tape(35)
        c.reclaim(range(22, 26))
    c.tag("D1")
    r = dict(enumerate(range(16)))
    v = list(range(16, 22))
    sig = {}
    last_adapt = 17 if adapt_j17 else 16

    def replay(j, tgt):
        a = sig[j]
        def dig(k):
            if k == 14 - j: return core.ONE
            t = k + j - 8
            return v[t] if t >= 0 else sig.get(-t)
        src = [dig(k) for k in range(-5, -5 + len(tgt))]
        neg = [dig(k) for k in range(-5, 8 - j) if k < -5 + len(tgt)]
        for w in tgt: c.xor(w, core.ONE, a)
        c.flip(neg)
        if j <= last_adapt:
            x, y = dig(-7), dig(-6)
            flip = [dig(k) for k in (-7, -6) if k + j < 8]
            c.flip(flip)
            ref = sig[7]; one = core.ONE if ref in flip else None
            c.xor(a, x, ref, one)
            core.NW.game_add(c, [x] + src, [y] + tgt, a, {}, len(c.free))
            c.xor(a, x, ref, one)
            c.xor(y, a, ref, one)
            c.flip(flip)
        else:
            core.NW.game_add(c, src, tgt, dig(-6), {}, len(c.free))
        c.flip(neg)
        for w in tgt: c.xor(w, core.ONE, a)

    for j in range(1, 19):
        a = sig[j] = r[16 - j]
        pos = {4: 1, 5: 0, 6: -2, 7: -4}.get(j, max(-5, 6 - 2 * j))
        for k in range(-1, pos - 1, -1):
            if k not in r: r[k] = c.alloc()[0]
        if j == 6:
            c.xor(r[-1], core.ONE, sig[4], sig[5])
            c.x(r[-2])
        elif j == 7:
            # pre-j=7: r[-4] = 0 (clean!), r[-3] = s5 ^ s6
            c.xor(r[-3], sig[5], sig[6])
        elif j == 8:
            # post-j=7 bit -5: r[-5] = 1 ^ s6 ^ s7
            c.xor(r[-5], core.ONE, sig[6], sig[7])

        def dig(k):
            if k == 14 - j: return core.ONE
            t = k + j - 8
            return v[t] if t >= 0 else sig.get(-t)

        tgt = [r[i] for i in range(pos, 16 - j)]
        src = [dig(k) for k in range(pos, 15 - j)] + [None]
        for x in tgt: c.xor(x, core.ONE, a)
        if j in (4, 5):
            neg = [dig(k) for k in range(pos, 8 - j)]
            cin = dig(pos - 1)
            c.flip(neg + [cin])
            core.plus(c, src, tgt, cin)
            c.flip(neg + [cin])
        elif j == 6:
            # ZERO ANDs! cin = a = sig[6] (not in src since dig(-2)=sig[4], dig(1)=sig[1])!
            neg = [dig(k) for k in range(pos, 8 - j)]
            c.flip(neg)
            core.plus(c, src, tgt, a)
            c.flip(neg)
        elif j == 7:
            # Wait: at j=7, pos=-4, dig(-4)=sig[5], dig(-3)=sig[4], ..., dig(0)=sig[1]!
            # So sig[6] is NOT in src! And cin = ~sig[6]!
            neg = [dig(k) for k in range(pos, 8 - j)]
            c.flip(neg)
            c.x(sig[6])
            core.plus(c, src, tgt, sig[6])
            c.x(sig[6])
            c.flip(neg)
        elif j <= 3:
            src[:3] = [core.ONE, -1, -2]
            neg = [t for t in src if isinstance(t, int) and t >= 0 and t in sig.values()]
            c.flip(neg)
            start = len(c.ops); blk = len(c.blocks)
            core.plus(c, src, tgt)
            def emit(slot, w):
                if slot == -2: c.x(w)
            assert c.ops[start][0] == "BBEG"
            c.ops[start + 1:-1] = splice(c, c.ops[start + 1:-1], {-1, -2}, a, emit)
            c.blocks[blk] = splice(c, c.blocks[blk], {-1, -2}, a, emit)
            c.flip(neg)
        else:
            neg = [dig(k) for k in range(pos, 8 - j)]
            c.flip(neg)
            if j <= last_adapt:
                x, y = dig(-7), dig(-6)
                flip = [dig(k) for k in (-7, -6) if k + j < 8]
                c.flip(flip)
                ref = sig[7]; one = core.ONE if ref in flip else None
                c.xor(a, x, ref, one)
                core.plus(c, [x] + src, [y] + tgt, a)
                c.xor(a, x, ref, one)
                c.xor(y, a, ref, one)
                c.flip(flip)
            else:
                core.plus(c, src, tgt, dig(-6))
            c.flip(neg)
        for x in tgt: c.xor(x, core.ONE, a)

    left = [r[-5], r[-4]]
    if retire:
        start = len(c.ops)
        m0, m1 = [c.hmr(t) for t in left]
        def recover():
            c.xor(r[-5], core.ONE, sig[6], sig[7])
            c.xor(r[-4], sig[5], sig[6])
            for j in range(8, 19): replay(j, [r[-5], r[-4]])
            c.z(r[-5], m0); c.z(r[-4], m1)
        c.install(start, recover)
        c.free_(left); left = []
    c.x(sig[1])
    return c, [r[i] for i in range(-3, 16)], left

def test_full_j6_2s():
    xs255 = np.arange(1, 256, dtype=np.int64)
    k255, n255, q255, dr255 = FD.norm_root_full_m(xs255, 6, small_n=SPECS[0]["small_n"])
    s1_255, _, _ = div1_param(q255, dr255, "2s", "s", "adapt")
    D255 = E.div2_dividend_m(s1_255, 18)
    z2_255, _, _ = A0.tapered_odd_div(q255, D255, 6, K=11, rows=19, F=1)
    p255 = -(z2_255[1] << 19)
    for jj in range(2, 21): p255 += (1 - z2_255[jj]) << (20 - jj)
    p255 ^= np.where(k255 <= 7, 0, k255 - 7)

    cols = [(w >> b) & 1 for w, nb in [(p255, 20), (q255, 6)] for b in range(nb)]
    terms = [()] + [(i,) for i in range(len(cols))] + list(combinations(range(len(cols)), 2))
    arr = [(1 << 255) - 1] + [bits(x) for x in cols] + [bits(cols[i] & cols[j]) for i, j in combinations(range(len(cols)), 2)]
    mask = solve(arr, bits(k255 >= 8))
    assert mask is not None
    hi = [term for i, term in enumerate(terms) if (mask >> i) & 1]
    lo = one_product([x[:63] for x in cols], (k255[:63] == 9).astype(int))[1]
    print(f"=== FULL CLEAN U5 FRONT [j6_2s] === SCALE ranks: hi={len(factors(hi)[1])}, lo={len(factors(lo)[1])}")

    c = core.Tape(35)
    x = list(range(22)); small = SPECS[0]["small_n"]
    c.tag("NORM")
    blk = c.begin_block(); flags = norm_fwd_q35(c, x, small); c.end_block(blk)
    ops, pool, live = c.ops, c.free[:], c.live
    c.ops = []; norm_rev_q35(c, x, flags, small, True); c.blocks[blk] = c.ops
    c.ops, c.free, c.live = ops, pool, live
    c.reclaim([24]); c.swap(24, 25); c.swap(25, 29); c.free_([29])
    c.tag("ROOT"); core.root.st_root(c, x, 6)
    c.tag("CENTRE")
    target = x[6:16]; qs = x[16:22]; cw = qs[0]; cp = c.alloc()[0]
    c.cx(cw, cp); core.A.frame(c, cw, target); c.flip(qs)
    core.plus(c, [core.ONE, cp] + qs + [core.ONE], target)
    c.flip(qs); core.A.frame(c, cw, target); c.cx(cw, cp); c.free_([cp]); c.flip(qs)

    c, d, _ = build_div1_j6_2s(c, retire=True, adapt_j17=False)
    q_w, (r2,) = emit_tapered_odd_div(c, d, list(range(16, 22)), 6, 11, 19, 1, tag_name="D2")
    p = q_w[::-1]; c.flip(p[:-1])
    v = list(range(16, 22)); fl = list(range(22, 25)); a, b, l = fl; h = 25

    c.tag("D2_LOW")
    start = len(c.ops); debt = c.hmr(r2)
    def rem():
        c.xor(r2, core.ONE, v[5], p[6], p[7])
        for i in range(4):
            c.cx(p[6 - i], p[5 - i]); c.ccx(v[i], p[5 - i], r2); c.cx(p[6 - i], p[5 - i])
        c.ccx(v[4], p[2], r2); c.z(r2, debt)
    c.install(start, rem); c.free_([r2])

    c.tag("SCALE")
    start = len(c.ops)
    t = c.and_compute(h, a)
    c.xor(p[0], h, t); c.cx(t, p[1])
    c.xor(a, h, t); c.cx(h, b); c.cx(h, l)
    mt = c.hmr(t); mh = c.hmr(h)
    def recover():
        def project(form):
            z = c.alloc()[0]; plain(c, z, p + v, form); return z
        def drop(z, form):
            m = c.hmr(z); c.free_([z]); plain(c, None, p + v, form, phase=m)
        e = and3(c, fl)
        z = project(hi); c.ccx(e, z, h); drop(z, hi)
        unand3(c, fl, e)
        z = project(lo); c.ccx(h, z, t); drop(z, lo)
        c.z(h, mh); c.z(t, mt)
        c.xor(a, h, t); c.cx(h, b); c.cx(h, l)
        c.xor(p[0], h, t); c.cx(t, p[1])
        c.and_erase(h, a, t, free=False)
    c.install(start, recover); c.free_([t, h])
    assert len(c.free) == 6 and c.peak == 35

    rev = c.rev(c.ops)
    tot = c.toffolis_exp(c.ops) + c.toffolis_exp(rev)
    print(f"  stages: {c.summary()}")
    print(f"  TOTAL CLEAN U5 FRONT [j6_2s] = {tot:.2f} T (vs council58 = 809.50 T -> delta = {tot-809.50:+.2f} T!)")

    xs = np.unique(np.r_[np.arange(1, 2000), np.arange(1, 3133453, 113)]).astype(np.int64)
    kt, nt, qt, drt = FD.norm_root_full_m(xs, 6, small_n=small)
    s1, _, _ = div1_param(qt, drt, "2s", "s", "adapt")
    D = E.div2_dividend_m(s1, 18)
    z2, _, _ = A0.tapered_odd_div(qt, D, 6, K=11, rows=19, F=1)
    pt = -(z2[1] << 19)
    for jj in range(2, 21): pt += (1 - z2[jj]) << (20 - jj)
    pt ^= np.where(kt <= 7, 0, kt - 7)

    sim = core.K.Sim(len(xs), 35, seed=9092)
    sim.set_word(range(22), xs)
    init = sim.q.copy()
    sim.run(c.ops)
    assert np.array_equal(sim.get_word(p, True), pt), "P mismatch!"
    assert np.array_equal(sim.get_word(v), qt - 64), "v mismatch!"
    assert np.array_equal(sim.get_word(fl), np.minimum(7, kt)), "k mismatch!"
    assert not sim.q[c.free].any(), "dirty free wires!"
    sim.run(rev)
    assert np.array_equal(sim.q, init)
    actual = sim.ang + (sim.sign.astype(np.uint64) << 63)
    expect = (offset(xs) + (((16 <= xs) & (xs <= 63)) | (xs <= 7)).astype(np.int64)).astype(np.uint64) << 61
    assert np.array_equal(actual, expect)
    print(f"  FULL U5 FRONT [j6_2s] VERIFIED 100% BIT-EXACT + EXACT PHASE ON {len(xs)} INPUTS! peak={c.peak}, 6 clean wires!")

if __name__ == "__main__":
    test_full_j6_2s()
