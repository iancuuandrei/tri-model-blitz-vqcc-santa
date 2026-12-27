"""Scratch Exp 5b: Measure & K.Sim-verify ALL DD7 DIV1 + DIV2 micro-optimizations on Tape(36)!
Tests:
  1. Baseline DD7 (f1=5, f2=2, r1=0, r2=3, neg=0)
  2. + pebble11.path(L, C) integrated into NW.plan / plus()
  3. + Last-row carry-only in DIV1 (t=-12, drops j=7 from DIV1_REC!)
  4. + Last-row carry-only in DIV2 (t=-9, drops j=7 from DIV2_REC!)
  5. + undo_first on DIV1 row 0 (t=5, top bit constant after framing!)
  6. + r1=7 and r1=6 variants
  7. + affine_erase post-reduction counts!
"""
import sys, importlib.util
from pathlib import Path
import numpy as np

W44 = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_front_ho_sub59k\work")
E38 = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_astra_wave10_m6_dd_q35")
sys.path.insert(0, str(W44))
sys.path.insert(1, str(E38))

import core
from core import Tape, ONE, plus, row, NW, K, norm_root, root
import pebble11
import arithmetic as a38
from affine_erase import find as aff_find, rewrite as aff_rewrite
from build import simplify

# Load #38/front.py explicitly
spec = importlib.util.spec_from_file_location("front38", E38 / "front.py")
front38 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(front38)

def patch_nw_with_pebble11(enable=True):
    """Monkey-patch NW.plan so any (L, C) where pebble11.path(L, C) beats NW.plan uses pebble11!"""
    if not hasattr(NW, "_orig_plan"):
        NW._orig_plan = NW.plan
    if not enable:
        NW.plan = NW._orig_plan
        return
    orig = NW._orig_plan
    cache = {}
    def better_plan(L, C):
        key = (L, C)
        if key not in cache:
            mv0, c0 = orig(L, C)
            mv1, c1 = pebble11.path(L, C) if L >= 1 else (None, float('inf'))
            if mv1 is not None and (mv0 is None or c1 < c0 - 1e-12):
                cache[key] = (list(mv1), c1)
            else:
                cache[key] = (mv0, c0)
        return cache[key]
    NW.plan = better_plan

def divider_opt(c, data, v, top, frac, rows, rule=0, offset=0, last_carry_only=False, undo_first_row=False):
    m = len(v)
    src = [ONE] + v + [ONE]
    r = dict(enumerate(data))
    start = len(data) - 1
    assert start == top + m + 3
    floor = start - rows
    assert -frac <= floor <= 0
    history = []
    for idx_row, t in enumerate(range(top, top - rows, -1)):
        a = t + m + 3
        s = r[a]
        if -frac <= t < 0: r[t] = c.alloc()[0]
        p = max(-frac, t)
        j = p - t
        W = [r[i] for i in range(p, a)]
        is_last = (idx_row == rows - 1)
        if not j:
            if idx_row == 0 and undo_first_row:
                # Top target W[-1] == s (copy from ext), so after framing W[-1] == 1!
                for z in W: c.xor(z, ONE, s)
                pos = len(c.ops)
                debts = NW.fwd(c, src, W, None)
                def _uf(W=W, debts=debts):
                    tp = W[-1]
                    bit = c.hmr(tp)
                    c.neg(bit)
                    c.free_([tp])
                    low = W[:-1]
                    c.flip(low)
                    NW.game_add(c, src, W, None, debts, len(c.free), top_phase=bit)
                    c.flip(low)
                    c.reclaim([tp])
                    c.x(tp)
                c.install(pos, _uf)
                for z in W: c.xor(z, ONE, s)
            elif t == -1 and offset:
                assert offset == 1 << (frac - 1)
                c.x(W[0]); row(c, s, src, W)
            elif t <= -2 and not (t == -2 and offset):
                c.x(W[0]); c.xor(W[1], v[0], s, ONE)
                row(c, s, src[2:], W[2:], v[0])
            elif t == -1:
                c.x(W[0]); c.x(s)
                for w in W[1:]: c.cx(s, w)
                plus(c, src[1:], W[1:], s)
                for w in W[1:]: c.cx(s, w)
                c.x(s)
            else:
                row(c, s, src, W)
        elif is_last and last_carry_only:
            # Last row: W = [r[-frac], ..., r[floor-1], r[floor]] where ONLY r[floor] = W[-1] survives!
            # W[:-1] = rem (length 2 for frac=5,rows=18 or frac=2,rows=18), NOT modified!
            # Wait: in s-frame, each w in W gets XOR(ONE, s), then we add src[j:] + cin to W, then unframe!
            # Since W[-1] is ONLY flipped by carry_out_of(W[:-1]) ^ src[j + len(W) - 1] (which is None when len(src[j:]) == len(W)-1!),
            # check src[j:] length!
            assert len(W) == 3, f"expected len(W)=3, got {len(W)}"
            # Check src[j:] for j=7, len(src)=9 -> src[7:] = [v[6], ONE] (length 2!) -> src[j+2] is None!
            assert len(src[j:]) == 2, f"len(src[j:])={len(src[j:])}"
            x0, x1, y = W[0], W[1], W[2]
            a_bit, b_bit = src[j], src[j + 1]  # [v[6], ONE]
            assert b_bit == ONE
            if rule == 9 or (rule >= 2 and j >= rule):
                # cin = src[j-1] = v[5] (ZERO mux!)
                cin = src[j - 1]
                # Frame x0, x1 by (ONE ^ s):
                # c1 = MAJ(x0^~s, a_bit, cin)  (1 AND!)
                # c2 = MAJ(x1^~s, ONE, c1) = (x1^~s) | c1 = 1 ^ ((~(x1^~s)) & (~c1)) = 1 ^ ((x1^s) & (~c1))!
                # Wait: y is framed by ~s, gets ^ c2, then unframed by ~s -> y ^= c2!
                i0 = len(c.ops)
                c.xor(x0, ONE, s)
                c.cx(cin, x0); c.cx(cin, a_bit)
                c1 = c.and_compute(x0, a_bit)
                c.cx(cin, a_bit); c.cx(cin, x0)
                c.cx(cin, c1)
                c.xor(x0, ONE, s)
                # Now c1 is carry into bit 1! Need y ^= (x1 ^ ~s) | c1 = 1 ^ ((x1^s) & ~c1):
                c.cx(s, x1); c.x(c1)
                undo = c.mirror(c.ops[i0:])
                c.x(y); c.ccx(x1, c1, y)
                c.ops.extend(undo)
                c.free_([c1])
            else:
                # Mux cin = src[j-1] if s==ref else src[j-2] (j=7 -> a=src[6]=v[5], b=src[5]=v[4]):
                ma, mb = src[j - 1], src[j - 2]
                i0 = len(c.ops)
                # Compute h = mb ^ ((ma ^ mb) & (s ^ ref ^ 1)) = ma if s==ref else mb
                c.xor(s, ref, ONE)
                c.cx(mb, ma)
                h = c.and_compute(ma, s)
                c.cx(mb, ma)
                c.xor(s, ref, ONE)
                c.cx(mb, h)
                # c1 = MAJ(x0^~s, a_bit, h)
                c.xor(x0, ONE, s)
                c.cx(h, x0); c.cx(h, a_bit)
                c1 = c.and_compute(x0, a_bit)
                c.cx(h, a_bit); c.cx(h, x0)
                c.cx(h, c1)
                c.xor(x0, ONE, s)
                # y ^= 1 ^ ((x1^s) & ~c1)
                c.cx(s, x1); c.x(c1)
                undo = c.mirror(c.ops[i0:])
                c.x(y); c.ccx(x1, c1, y)
                c.ops.extend(undo)
                c.free_([c1, h])
            # NOTE: history does NOT record this last row because rem = [x0, x1] was NOT modified!!
        else:
            if j == 1: ref = s
            front38.tail(c, s, src, W, j, ref, rule)
            history.append((s, j))
    rem = [r[i] for i in range(-frac, floor)]
    assert len(rem) in (1, 2)
    c.tag(c.tags[-1][1] + '_REC')
    start_i = len(c.ops)
    marks = [c.hmr(w) for w in rem]
    def undo():
        if frac == 1 and offset: pass
        else: c.x(rem[0])
        if len(rem) > 1:
            if frac == 2 and offset: c.xor(rem[1], ONE, v[0], r[m + 3 - frac])
            else: c.xor(rem[1], v[0], r[m + 3 - frac])
        for s_h, j_h in history:
            front38.tail(c, s_h, src, rem, j_h, ref, rule, replay=True)
        for w, b in zip(rem, marks): c.z(w, b)
    c.install(start_i, undo)
    c.free_(rem)
    c.flip([r[i] for i in range(floor, start)])
    return [r[i] for i in range(floor, start + 1)]

def run_cfg(name, r1=0, r2=3, use_p11=False, lc1=False, lc2=False, uf1=False, verify=True):
    patch_nw_with_pebble11(use_p11)
    c = Tape(36)
    X = list(range(22))
    c.tag('NORM'); F = norm_root.st_norm(c, X)
    c.tag('ROOT'); root.st_root(c, X, 7)
    c.tag('CENTRE'); root.st_centre(c, X, 7)
    delta, v = X[:15], X[15:]
    c.tag('DIV1')
    ext = c.alloc()[0]; c.cx(delta[-1], ext)
    D = divider_opt(c, delta + [ext], v, 5, 5, 18, rule=r1, last_carry_only=lc1, undo_first_row=uf1)
    c.flip(D)
    c.tag('DIV2')
    P = divider_opt(c, D, v, 8, 2, 18, rule=r2, last_carry_only=lc2, undo_first_row=False)
    st = c.summary()
    raw = sum(f + b for _, _, _, f, b in st)
    # Count affine_erase hits on full closed front+rev!
    full_ops = c.ops + c.rev(c.ops)
    c2 = Tape(36); c2.ops = full_ops
    lines = K.kmx_text(c2, list(range(22))).splitlines()
    while True:
        a = simplify(lines)
        if len(a) == len(lines): break
        lines = a
    hits = aff_find(lines)
    post = raw - len(hits)
    d1 = sum(f + b for nm, _, _, f, b in st if nm.startswith("DIV1"))
    d2 = sum(f + b for nm, _, _, f, b in st if nm.startswith("DIV2"))
    if verify:
        s = K.Sim(1000, 36, seed=123)
        x = np.r_[np.arange(1, 201), np.random.default_rng(7).integers(1, 3133453, 800)]
        import numeric as num44
        k, _, q, dr = num44.M.norm_root(x)
        d = 2 * q + 1
        a_exp, _ = a38.div(d, 7, dr, 5, 18, 5, 0, r1)
        p_exp, _ = a38.div(d, 7, ~a_exp, 8, 18, 2, 0, r2)
        s.set_word(range(22), x)
        start_q = s.q.copy()
        s.run(c.ops)
        obs = s.get_word(P, True)
        assert np.array_equal(obs, p_exp), f"P mismatch on {name}!"
        assert not s.q[c.free].any(), f"dirty free on {name}!"
        s.run(c.rev(c.ops))
        assert np.array_equal(s.q, start_q), f"rev state mismatch on {name}!"
        assert not s.sign.any(), f"nonzero HMR signs on {name}: {s.sign.sum()}!"
    print(f"{name:34s} | DIV1={d1:6.2f} DIV2={d2:6.2f} | raw={raw:6.2f} aff=-{len(hits):2d} POST={post:6.2f} (peak={c.peak})", flush=True)

for cfg in [
    ("baseline r1=0 r2=3",          0, 3, False, False, False, False),
    ("+ pebble11",                  0, 3, True,  False, False, False),
    ("+ last_carry_only (D1+D2)",   0, 3, True,  True,  True,  False),
    ("+ undo_first D1",             0, 3, True,  True,  True,  True),
    ("r1=7 r2=3 + all opts",        7, 3, True,  True,  True,  True),
    ("r1=6 r2=3 + all opts",        6, 3, True,  True,  True,  True),
]:
    run_cfg(*cfg)
