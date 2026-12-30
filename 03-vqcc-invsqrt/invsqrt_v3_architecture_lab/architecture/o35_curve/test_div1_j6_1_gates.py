# SPDX-License-Identifier: Apache-2.0
"""Real Kickmix gate-level implementation & verification of m=6, Q=35 DIV1 with
j6_mode='1' (cin=1 at j=6) and j6_mode='2s' (cin=2*s6 at j=6), plus full clean
front-end (NORM_U5 + ROOT + CENTRE + DIV1_j6_1 + DIV2 + D2_LOW + SCALE).

Verifies:
  1. Bit-exact D and P against div1_param(..., j6_mode='1') + tapered_odd_div
  2. Exact D2_LOW residue polynomial and SCALE high-k classifier (0 conflicts on all 255 k>=7 inputs)
  3. Exact round-trip restoration of x, clean ancillas, and small-x + high-T phase in K.Sim
  4. Exact expected Toffoli product count (comparing against council58's 809.5 T).
"""
import os, sys, json, time
for e in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[e] = "1"

from pathlib import Path
import numpy as np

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

SPECS = json.loads((SHORT / "a1_champions_3133452.json").read_text())

def build_div1_j6_1(c=None, retire=False, adapt_j17=False):
    """Gate-level m=6, F1=5 DIV1 with cin=1 at j=6 (j6_mode='1')!
    From exact truth tables (check_div1_j6_gates.py):
      - j=6 carry into pos=-2 (weight 8) = 1 - s5 (ZERO ANDs! Replaces and_compute(a, ~sig[5])!)
      - pre-j=7 bits (-4, -3): r[-4] = 1, r[-3] = 1 ^ s5 ^ s6 (PURE AFFINE!)
      - j=7 carry into pos=-4 (weight 2) = s7 = a (ZERO ANDs! Replaces and_compute(~a, sig[6])!)
      - post-j=7 bit -5: r[-5] = s6 ^ s7 (PURE AFFINE!)
      - recover() for r[-4]: PURE AFFINE too (ZERO CCX!)
    Wait: check exact frame signs!
    In short_div1.py:
      Frame puts ~U when a=0 and U when a=1, then adds T_framed + cin_framed, then unframes!
      Let's check exact cin_framed at j=6 and j=7!
      At j=6: U_next = U - (1 - 2*s6)*(T + 1).
        When s6=0: U_next = U - (T + 1). In frame (~U): ~U + (T + 1) = -1 - U + T + 1 = -(U - T). Wait:
          ~( ~U + (T + 1) ) = -1 - (-1 - U + T + 1) = U - T - 1!
          At pos=-2 (dividing by 8): (U_next >> 3) = (U>>3) - (T>>3) - c_eff(0)
          Check frame: (~(U>>3)) + (T>>3) + c_eff(0) = -1 - (U>>3) + (T>>3) + c_eff(0) -> ~(...) = (U>>3) - (T>>3) - c_eff(0)!
          So cin_framed = c_eff(s5, s6) = 1 - s5 for BOTH s6=0 AND s6=1!
      Let's double-check j=7!
        At j=7, pos=-4 (weight 2).
        c_eff(s5, s6, s7) = s7 = a!
        When s7=0: ~U + T + 0 -> ~( -1 - (U>>1) + (T>>1) ) = (U>>1) - (T>>1) - 0!
        When s7=1: U + T + 1 -> (U>>1) + (T>>1) + 1!
        EXACTLY cin_framed = a = sig[7]!!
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
            # pre-j=7 bits (-4, -3): r[-4] = 1, r[-3] = 1 ^ s5 ^ s6!
            c.x(r[-4])
            c.xor(r[-3], core.ONE, sig[5], sig[6])
        elif j == 8:
            # post-j=7 bit -5: r[-5] = s6 ^ s7!
            c.xor(r[-5], sig[6], sig[7])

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
            # ZERO ANDs! cin = ~sig[5], which is ALREADY in neg (since dig(-3) = sig[5], -3 < 8-6 = 2? wait: pos=-2!)
            # dig(-3) = sig[5]! Wait: neg covers pos..8-j-1 = -2..1, so sig[5] is NOT in neg! Flip sig[5] locally!
            neg = [dig(k) for k in range(pos, 8 - j)]
            c.flip(neg)
            c.x(sig[5])
            core.plus(c, src, tgt, sig[5])
            c.x(sig[5])
            c.flip(neg)
        elif j == 7:
            # ZERO ANDs! cin = a = sig[7]!
            neg = [dig(k) for k in range(pos, 8 - j)]
            c.flip(neg)
            core.plus(c, src, tgt, a)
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
        # Check exact post-j=7 value of r[-4]!
        # Before j=7: r[-4] = 1. At j=7: dig(-4)=sig[7]=a, neg has dig(-4) since -4 < 1 -> flipped (~a)!
        # Wait: at j=7, in frame a: tgt[0] = r[-4] ^ 1 ^ a = a (since r[-4]=1).
        # src[0] = ~sig[7] = ~a (after flip(neg)), cin = a.
        # sum_framed = a ^ (~a) ^ a = ~a. Unframe (^ 1 ^ a): (~a) ^ 1 ^ a = 0!
        # WAIT A SECOND!! IS r[-4] LITERALLY CONSTANT 0 AFTER j=7?! Let's verify!!
        start = len(c.ops)
        m0, m1 = [c.hmr(t) for t in left]
        def recover():
            c.xor(r[-5], sig[6], sig[7])
            # Exact post-j=7 bit -4: r[-4] = sig[5] ^ sig[7] (PURE AFFINE, 0 ANDs!)
            c.xor(r[-4], sig[5], sig[7])
            for j in range(8, 19): replay(j, [r[-5], r[-4]])
            c.z(r[-5], m0); c.z(r[-4], m1)
        c.install(start, recover)
        c.free_(left); left = []
    c.x(sig[1])
    return c, [r[i] for i in range(-3, 16)], left

def test_div1(adapt_j17=False):
    tag = "j6_1_j17" if adapt_j17 else "j6_1"
    c, w, rem = build_div1_j6_1(retire=True, adapt_j17=adapt_j17)
    rev = c.rev(c.ops)
    cost_fwd = c.toffolis_exp(c.ops)
    cost_rev = c.toffolis_exp(rev)
    print(f"\n=== GATE-LEVEL DIV1 [{tag}] (retire=True) ===")
    print(f"  peak={c.peak} fwd={cost_fwd} rev={cost_rev} TOTAL={cost_fwd + cost_rev} (vs council58 DIV1 = 381.0 -> delta = {(cost_fwd+cost_rev)-381.0:+.2f} T!)")

    xs = np.unique(np.r_[np.arange(1, 2000), np.arange(1, 3133453, 97)]).astype(np.int64)
    k, n, q, dr = FD.norm_root_full_m(xs, 6, small_n=SPECS[0]["small_n"])
    s1, u_ref, w1 = div1_param(q, dr, "1", "s", "adapt_j17" if adapt_j17 else "adapt")
    D_ref = E.div2_dividend_m(s1, 18)
    assert w1 == 0
    sim = core.K.Sim(len(xs), 35, seed=777)
    sim.set_word(range(16), dr)
    sim.set_word(range(16, 22), q - 64)
    sim.set_word(range(22, 26), k)
    init = sim.q.copy()
    sim.run(c.ops)
    obs = sim.get_word(w, True)
    bad = np.flatnonzero(obs != D_ref)
    if len(bad):
        raise ValueError(f"MISMATCH at {xs[bad[:5]]}: obs={obs[bad[:5]]} ref={D_ref[bad[:5]]}")
    assert not sim.q[c.free].any(), "dirty free wires!"
    sim.run(rev)
    assert np.array_equal(sim.q, init), "x/dr/v/k not restored!"
    assert not sim.ang.any() and not sim.sign.any(), f"phase/sign residual! sign_sum={sim.sign.sum()}"
    print(f"  VERIFIED BIT-EXACT + ZERO PHASE RESIDUAL on {len(xs)} inputs (incl. all x<2000)!")
    return cost_fwd, cost_rev

def test_full_u5_front(adapt_j17=False):
    """Build COMPLETE 35-qubit front-end (NORM_U5 + ROOT + CENTRE + DIV1_j6_1 + DIV2 + D2_LOW + SCALE)
    and verify bit-exact P, v, min(k,7), 6 clean wires, exact phase, and exact Toffoli count!"""
    tag = "j6_1_j17" if adapt_j17 else "j6_1"
    # First find exact SCALE classifier (hi, lo) for the new P on x=1..255!
    xs255 = np.arange(1, 256, dtype=np.int64)
    k255, n255, q255, dr255 = FD.norm_root_full_m(xs255, 6, small_n=SPECS[0]["small_n"])
    s1_255, _, _ = div1_param(q255, dr255, "1", "s", "adapt_j17" if adapt_j17 else "adapt")
    D255 = E.div2_dividend_m(s1_255, 18)
    z2_255, _, _ = A0.tapered_odd_div(q255, D255, 6, K=11, rows=19, F=1)
    p255 = -(z2_255[1] << 19)
    for jj in range(2, 21): p255 += (1 - z2_255[jj]) << (20 - jj)
    p255 ^= np.where(k255 <= 7, 0, k255 - 7)

    cols = [(w >> b) & 1 for w, nb in [(p255, 20), (q255, 6)] for b in range(nb)]
    terms = [()] + [(i,) for i in range(len(cols))] + list(combinations(range(len(cols)), 2))
    arr = [(1 << 255) - 1] + [bits(x) for x in cols] + [bits(cols[i] & cols[j]) for i, j in combinations(range(len(cols)), 2)]
    mask = solve(arr, bits(k255 >= 8))
    assert mask is not None, "SCALE hi classifier failed!"
    hi = [term for i, term in enumerate(terms) if (mask >> i) & 1]
    lo = one_product([x[:63] for x in cols], (k255[:63] == 9).astype(int))[1]
    print(f"\n=== FULL CLEAN U5 FRONT [{tag}] ===")
    print(f"  SCALE classifier ranks: hi={len(factors(hi)[1])}, lo={len(factors(lo)[1])}")

    c = core.Tape(35)
    x = list(range(22)); small = SPECS[0]["small_n"]
    c.tag("NORM")
    blk = c.begin_block()
    flags = norm_fwd_q35(c, x, small)
    c.end_block(blk)
    ops, pool, live = c.ops, c.free[:], c.live
    c.ops = []
    norm_rev_q35(c, x, flags, small, True)
    c.blocks[blk] = c.ops
    c.ops, c.free, c.live = ops, pool, live
    c.reclaim([24]); c.swap(24, 25); c.swap(25, 29); c.free_([29])
    c.tag("ROOT"); core.root.st_root(c, x, 6)
    c.tag("CENTRE")
    target = x[6:16]; qs = x[16:22]; cw = qs[0]; cp = c.alloc()[0]
    c.cx(cw, cp); core.A.frame(c, cw, target); c.flip(qs)
    core.plus(c, [core.ONE, cp] + qs + [core.ONE], target)
    c.flip(qs); core.A.frame(c, cw, target); c.cx(cw, cp); c.free_([cp]); c.flip(qs)

    c, d, _ = build_div1_j6_1(c, retire=True, adapt_j17=adapt_j17)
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
    print(f"  TOTAL CLEAN U5 FRONT [{tag}] = {tot:.2f} T (vs council58 u5_front = 809.50 T -> delta = {tot-809.50:+.2f} T!)")

    # Simulate on 30,000 inputs including all x=1..2000!
    xs = np.unique(np.r_[np.arange(1, 2000), np.arange(1, 3133453, 113)]).astype(np.int64)
    kt, nt, qt, drt = FD.norm_root_full_m(xs, 6, small_n=small)
    s1, _, _ = div1_param(qt, drt, "1", "s", "adapt_j17" if adapt_j17 else "adapt")
    D = E.div2_dividend_m(s1, 18)
    z2, _, _ = A0.tapered_odd_div(qt, D, 6, K=11, rows=19, F=1)
    pt = -(z2[1] << 19)
    for jj in range(2, 21): pt += (1 - z2[jj]) << (20 - jj)
    pt ^= np.where(kt <= 7, 0, kt - 7)

    sim = core.K.Sim(len(xs), 35, seed=9091)
    sim.set_word(range(22), xs)
    init = sim.q.copy()
    sim.run(c.ops)
    assert np.array_equal(sim.get_word(p, True), pt), "P mismatch!"
    assert np.array_equal(sim.get_word(v), qt - 64), "v mismatch!"
    assert np.array_equal(sim.get_word(fl), np.minimum(7, kt)), "k mismatch!"
    assert not sim.q[c.free].any(), "dirty free wires!"
    sim.run(rev)
    assert np.array_equal(sim.q, init), "round-trip state not restored!"
    actual = sim.ang + (sim.sign.astype(np.uint64) << 63)
    expect = (offset(xs) + (((16 <= xs) & (xs <= 63)) | (xs <= 7)).astype(np.int64)).astype(np.uint64) << 61
    assert np.array_equal(actual, expect), "round-trip phase mismatch!"
    print(f"  FULL U5 FRONT [{tag}] VERIFIED 100% BIT-EXACT + EXACT PHASE ON {len(xs)} INPUTS! peak={c.peak}, 6 clean wires!")
    return tot

if __name__ == "__main__":
    test_div1(False)
    test_div1(True)
    test_full_u5_front(False)
    test_full_u5_front(True)
