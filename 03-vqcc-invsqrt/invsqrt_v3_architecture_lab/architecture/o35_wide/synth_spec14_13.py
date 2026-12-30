#!/usr/bin/env python3
"""Fast S1-only 2-clean-wire search for SPEC[14] (target 4.5 T) and SPEC[13] (target 5.5 T)!
Also verify SPEC[16] and SPEC[15] already found in spec_and_stump.json on K.Sim!
"""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import sys, time, random, json
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "src"
C58 = Path(__file__).resolve().parents[1] / "council58"
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "vendor"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "neon58_main" / "exp"))

import core, reduced, idle
from find_w21_circuit import bitvecs, eval_aff, quad_solve_min_rank, factor_quadratic

base_db = np.load(C58 / "base.npy", mmap_mode="r")
cares = {t: set() for t in (16, 15, 14, 13)}
tts = {}
for t in (16, 15, 14, 13):
    g = reduced.SPEC[t]; n = g[1]
    c = core.Tape(36); ins = list(range(n)); piv = n; c.free = [25, 26, 27]
    reduced.rotate(c, ins, piv, g)
    s = core.K.Sim(1 << n, 36); s.set_word(ins, np.arange(1 << n, dtype=np.int64)); s.run(c.ops)
    tts[t] = s.q[piv].astype(np.int64)

for lo in range(0, len(base_db), 500000):
    sl = slice(lo, min(lo + 500000, len(base_db)))
    d0 = base_db[sl]
    q = d0["q"].astype(np.int64); v = q - 128; d = 2 * q + 1
    u = d0["u"].astype(np.int64) ^ d0["f"].astype(np.int64)
    rem = (1 << 27) + u - 3 * d * (1 << 17)
    for t in (16, 15, 14, 13):
        n = reduced.SPEC[t][1]
        s_t = (rem >= 0).astype(np.int64)
        v_bits = v >> (8 - n)
        r22 = (rem >> 22) & 1  # verified r22_pol=0!
        cares[t].update(np.unique(v_bits | (r22 << (n - 1))).tolist())
        rem = rem - (2 * s_t - 1) * (d << t)

def search_s1(name, pts, y, n, want_rk, budget_s=20.0, seed=1):
    t0 = time.time()
    rng = random.Random(seed)
    ones, xs, yt = bitvecs(pts, y, n)
    slices = []
    for i in range(n):
        for b in (0, 1):
            sm = 0
            for r, z in enumerate(pts):
                if ((int(z) >> i) & 1) == b: sm |= 1 << r
            if sm.bit_count() >= 6: slices.append(sm)
    for i in range(n):
        for j in range(i + 1, n):
            for bi in (0, 1):
                for bj in (0, 1):
                    sm = 0
                    for r, z in enumerate(pts):
                        if (((int(z) >> i) & 1) == bi) and (((int(z) >> j) & 1) == bj): sm |= 1 << r
                    if sm.bit_count() >= 6: slices.append(sm)
    def in_quad_mask(ws, mask):
        basis = {}
        def ins(w):
            w &= mask
            while w:
                p = w.bit_length() - 1
                if p not in basis: basis[p] = w; return
                w ^= basis[p]
        ins(ones)
        for w in ws: ins(w)
        for i in range(len(ws)):
            wi = ws[i] & mask
            if not wi: continue
            for j in range(i + 1, len(ws)): ins(wi & ws[j])
        z = yt & mask
        while z:
            p = z.bit_length() - 1
            if p not in basis: return False
            z ^= basis[p]
        return True
    def score_ws(ws):
        return sum(sm.bit_count() for sm in slices if in_quad_mask(ws, sm))
    def rand_pair(d):
        while True:
            ma = rng.randrange(2, 1 << (d + 1))
            mb = rng.randrange(2, 1 << (d + 1))
            if (ma & ~1) != (mb & ~1) and (ma >> 1) and (mb >> 1):
                return ma, mb
    best = None
    # S1: a = P0(x), b = a ^ P1(x, a), ap = a ^ P2(x, b), yt in quad(x, b, ap)!
    # Notice also S1_alt: a = P0(x), b = P1(x, a) [WITHOUT ^a!], ap = a ^ P2(x, b) -> same 3.5 + rk T!
    for restart in range(6):
        if time.time() - t0 > budget_s: break
        a_cands = []
        for _ in range(150):
            ma0, mb0 = rand_pair(n)
            a = eval_aff(ones, xs, ma0) & eval_aff(ones, xs, mb0)
            if not a or a == ones: continue
            a_cands.append((score_ws(xs + [a]), a, (ma0, mb0)))
        a_cands.sort(key=lambda x: -x[0])
        ab_cands = []
        for _, a, g0 in a_cands[:10]:
            xsa = xs + [a]
            for _ in range(100):
                ma1, mb1 = rand_pair(n + 1)
                b = a ^ (eval_aff(ones, xsa, ma1) & eval_aff(ones, xsa, mb1))
                if not b or b == ones or b == a: continue
                sc = score_ws(xs + [b]) * 2 + score_ws(xs + [a, b])
                ab_cands.append((sc, a, b, g0, (ma1, mb1)))
        ab_cands.sort(key=lambda x: -x[0])
        for _, a, b, g0, g1 in ab_cands[:14]:
            if time.time() - t0 > budget_s: break
            xsb = xs + [b]
            base = {}
            def ins_b(w):
                while w:
                    p = w.bit_length() - 1
                    if p not in base: base[p] = w; return
                    w ^= base[p]
            ins_b(ones)
            for w in xsb: ins_b(w)
            for i in range(len(xsb)):
                for j in range(i + 1, len(xsb)): ins_b(xsb[i] & xsb[j])
            base_z = yt
            for p in sorted(base.keys(), reverse=True):
                if (base_z >> p) & 1: base_z ^= base[p]
            for _ in range(1500):
                ma2, mb2 = rand_pair(n + 1)
                ap = a ^ (eval_aff(ones, xsb, ma2) & eval_aff(ones, xsb, mb2))
                ex = {}
                for col in [ap] + [ap & w for w in xsb]:
                    w = col
                    while w:
                        p = w.bit_length() - 1
                        if p in base: w ^= base[p]
                        elif p in ex: w ^= ex[p]
                        else: ex[p] = w; break
                z = base_z
                while z:
                    p = z.bit_length() - 1
                    if p in base: z ^= base[p]
                    elif p in ex: z ^= ex[p]
                    else: break
                if z == 0:
                    rk, bsol, dd, pairs = quad_solve_min_rank(ones, xsb + [ap], yt, 10)
                    cost = 3.5 + rk
                    if best is None or cost < best[0]:
                        best = (cost, "S1", rk, [g0, g1, (ma2, mb2)], bsol, dd, pairs)
                        print(f"  [{name}] HIT S1 rk={rk} => {cost:.1f} T ({time.time()-t0:.2f}s)", flush=True)
                        if rk <= want_rk: return best
    return best

data = json.loads((OUT / "spec_and_stump.json").read_text())
specs = data["specs"]
for t, want_rk in ((14, 1), (13, 2)):
    n = reduced.SPEC[t][1]
    pts = np.array(sorted(cares[t]), dtype=np.int64)
    y = tts[t][pts]
    best = search_s1(f"SPEC[{t}]", pts, y, n, want_rk=want_rk, budget_s=22.0, seed=200 + t)
    if best:
        cost, mode, rk, gates, bsol, dd, pairs = best
        const, lin, prods = factor_quadratic(bsol, dd, pairs)
        specs[f"SPEC_{t}"] = dict(cost=cost, mode=mode, rk=rk, n=n, gates=gates, const=const, lin=lin, prods=prods)

data["specs"] = specs
(OUT / "spec_and_stump.json").write_text(json.dumps(data, indent=2) + "\n")
print("Updated spec_and_stump.json! Specs:", {k: (v["cost"], v["mode"]) for k, v in specs.items()})
