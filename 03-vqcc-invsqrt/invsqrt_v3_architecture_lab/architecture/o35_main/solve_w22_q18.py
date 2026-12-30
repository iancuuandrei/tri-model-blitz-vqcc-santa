# SPDX-License-Identifier: Apache-2.0
"""Targeted algebraic + structured shear search for the last two non-tight Boolean functions:
  1. HEAD rev w22 (n=7, M=95, deg=4, C=3 free wires): currently 6.0 T (3 int + 3 out).
     Targets:
       - 5.0 T zero-HMR: 3 int + 2 out (MC=5)
       - 5.0 T zero-HMR overwrite-shear: a=m0(x), b=m1(x), c=m2(x,b), a'=a^m3'(x,b,c), rk<=1 in (x,b,c,a')
       - 5.5 T 1-CCZ overwrite-shear: a=m0(x), b=m1(x,a), c=m2(x,b), a'=a^m3'(x,b,c), rk<=1 in (x,b,c,a')
  2. END restore q18 (n=7, M=95, deg=4, C=2 free wires): currently 6.5 T (shear.restore18: 3 int + 3 out + 0.5 CANDC).
     Targets:
       - 5.0 T zero-HMR: 2 int + 3 out OR (a=m0(x), b=m1(x), a'=a^m2'(x,b)) with rk<=2
       - 5.5 T 1-CCZ overwrite-shear: a=m0(x), b=m0^m1(x,a), a'=a^m2'(x,b) with rk<=2
       - 6.0 T zero-HMR overwrite-shear: a=m0(x), b=m1(x), a'=a^m2'(x,b) with rk<=3
Also runs exact Gr(4, 7) (11,811 subspaces) check for MC <= 3 on both w22 and q18!
"""
import sys
import time
import random
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
COUNCIL58 = HERE.parent / "council58"
for _p in (str(HERE), str(COUNCIL58), str(COUNCIL58 / "engine"), str(COUNCIL58 / "engine" / "vendor")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from fast_synth import load_cache, care_bitvecs, eval_aff, min_quad_rank
from probe_grassmann import check_grassmannian
import formulae


def eval_prog_internal(prog, ones, xs):
    """Evaluate internal gates of a formulae.py @graph dict on bitvectors xs."""
    n = len(xs)
    ws = list(xs)
    for g in prog["gates"]:
        lv = 0
        for idx in g["left"]:
            lv ^= ones if idx < 0 else ws[idx]
        rv = 0
        for idx in g["right"]:
            rv ^= ones if idx < 0 else ws[idx]
        ws.append(lv & rv)
    return ws


def check_prog(name, prog, ins, y):
    cv = care_bitvecs(ins, y)
    assert cv is not None
    M, ones, xs, yt = cv
    ws = eval_prog_internal(prog, ones, xs)
    out = 0
    for idx in prog["outputs"][0]:
        out ^= ones if idx < 0 else ws[idx]
    assert out == yt, f"{name} mismatch!"
    print(f"  Verified {name}: n={len(xs)}, M={M}, gates={len(prog['gates'])}", flush=True)
    return M, ones, xs, yt, ws


def lin_span_and_red(ones, vecs):
    """Build GF(2) echelon basis for quadratic span of vecs."""
    cols = [ones] + list(vecs)
    m = len(vecs)
    for i in range(m):
        vi = vecs[i]
        for j in range(i + 1, m):
            cols.append(vi & vecs[j])
    b = {}
    for w in cols:
        while w:
            p = w.bit_length() - 1
            if p not in b:
                b[p] = w
                break
            w ^= b[p]
    return b


def in_span(b, w):
    for p in sorted(b.keys(), reverse=True):
        if (w >> p) & 1:
            w ^= b[p]
    return w == 0


def precompute_linear_forms(ones, vecs):
    k = len(vecs)
    out = [0] * (1 << k)
    for i in range(k):
        bi = 1 << i; vi = vecs[i]
        for m in range(bi):
            out[m | bi] = out[m] ^ vi
    return out


def search_overwrite_2wire(name, ones, xs, yt, seed_m0_m1=None, indep_b=False, n_trials=4000, target_rk=2):
    """Search 2-wire overwrite shear:
      a = m0(x)
      b = m1(x) [if indep_b] else m0(x) ^ m1(x, a)
      a' = a ^ m2'(x, b)
      Check if yt in quad_span(x, b, a') with rank <= target_rk!
    Note:
      - If indep_b=True: cost = 3 + rk (ZERO HMR!! So rk<=3 -> 6.0 T, rk<=2 -> 5.0 T!)
      - If indep_b=False: cost = 3 + rk + 0.5 (so rk<=2 -> 5.5 T!)
    """
    n = len(xs)
    rng = random.Random(20261230 + (1 if indep_b else 0))
    lvals_x = precompute_linear_forms(ones, xs)
    N_lin = 1 << n

    def rand_pair(k_bits):
        while True:
            a = rng.randrange(1, 1 << k_bits)
            b = rng.randrange(1, 1 << k_bits)
            if a != b:
                return a, rng.randrange(2), b, rng.randrange(2)

    def eval_pair(lv, a, ca, b, cb):
        return (lv[a] ^ (ones if ca else 0)) & (lv[b] ^ (ones if cb else 0))

    best = (99, None)
    t0 = time.time()

    # Phase 1: If seed (m0, m1) given, test MANY m2'(x, b) on it first!
    seeds = []
    if seed_m0_m1 is not None:
        seeds.extend(seed_m0_m1)
    for _ in range(n_trials):
        p0 = rand_pair(n)
        if indep_b:
            p1 = rand_pair(n)
        else:
            p1 = rand_pair(n + 1)
        seeds.append((p0, p1))

    hits_span = 0
    for idx, (p0, p1) in enumerate(seeds):
        a = eval_pair(lvals_x, *p0)
        if indep_b:
            b = eval_pair(lvals_x, *p1)
        else:
            lvals_xa = lvals_x + [v ^ a for v in lvals_x]
            b = a ^ eval_pair(lvals_xa, *p1)
        # First check if yt is ALREADY in quad_span(x, a, b) (only 2 internal ANDs!)
        if idx < 200:
            b2 = lin_span_and_red(ones, xs + [a, b])
            if in_span(b2, yt):
                r = min_quad_rank(ones, xs + [a, b], yt, max_null_enum=8)
                if r is not None and r[0] <= 3:
                    print(f"    *** 2-INTERNAL HIT {name}!! rk={r[0]} (tot={2+r[0]} T!) ***", flush=True)
                    return dict(kind="2int", p0=p0, p1=p1, rk=r[0], sol=r)
        # Build base quad_span(x, b)
        base = lin_span_and_red(ones, xs + [b])
        lvals_xb = lvals_x + [v ^ b for v in lvals_x]
        # Test random m2'(x, b) — more samples on seed_m0_m1!
        n_m2 = 2500 if (seed_m0_m1 is not None and idx < len(seed_m0_m1)) else 25
        for _ in range(n_m2):
            p2 = rand_pair(n + 1)
            ap = a ^ eval_pair(lvals_xb, *p2)
            # Fast check: is yt in quad_span(x, b, ap)?
            extra = {}
            for col in [ap, ap & b] + [ap & w for w in xs]:
                w = col
                while w:
                    p = w.bit_length() - 1
                    if p in base: w ^= base[p]
                    elif p in extra: w ^= extra[p]
                    else: extra[p] = w; break
            z = yt
            for p in sorted(base.keys(), reverse=True):
                if (z >> p) & 1: z ^= base[p]
            while z:
                p = z.bit_length() - 1
                if p in extra: z ^= extra[p]
                else: break
            if z == 0:
                hits_span += 1
                r = min_quad_rank(ones, xs + [b, ap], yt, max_null_enum=12)
                if r is not None and r[0] < best[0]:
                    best = (r[0], (p0, p1, p2, r))
                    cost = 3.0 + r[0] + (0.0 if indep_b else 0.5)
                    print(f"    NEW BEST {name} (indep_b={indep_b}): rk={r[0]} -> {cost:.1f} T! (trial {idx}, span_hits={hits_span}, {time.time()-t0:.1f}s)", flush=True)
                    if r[0] <= target_rk:
                        return dict(kind="2wire_shear", indep_b=indep_b, p0=p0, p1=p1, p2=p2, rk=r[0], cost=cost, sol=r)
    print(f"  Done {name} (indep_b={indep_b}): {len(seeds)} seeds, {hits_span} span hits, best rk={best[0]} in {time.time()-t0:.1f}s", flush=True)
    return best[1]


def search_w22_perturb(ones, xs, yt, ws_orig, n_trials=4000):
    """Perturb formulae.w22's 3 internal gates (m0, m1, m2) to test if rk<=2 (5.0 T!) is reachable,
    AND test 4-internal overwrite shear (a=m0, b=m1, c=m2, a'=a^m3') for rk<=1 (5.0/5.5 T)!"""
    n = len(xs)
    m0, m1, m2 = ws_orig[n], ws_orig[n + 1], ws_orig[n + 2]
    r0 = min_quad_rank(ones, xs + [m0, m1, m2], yt, max_null_enum=20)
    print(f"  Baseline formulae.w22 (m0,m1,m2) min_quad_rank = {r0[0]} (tot={3+r0[0]} T)", flush=True)

    # 1. Exhaustively/randomly replace ONE of m2 (keep m0, m1) and check rk <= 2!
    rng = random.Random(20261231)
    lvals_x01 = precompute_linear_forms(ones, xs + [m0, m1])
    base01 = lin_span_and_red(ones, xs + [m0, m1])
    t0 = time.time()
    best_rk = r0[0]
    span_hits = 0
    for trial in range(n_trials):
        a = rng.randrange(1, 1 << (n + 2))
        b = rng.randrange(1, 1 << (n + 2))
        if a == b: continue
        ca, cb = rng.randrange(2), rng.randrange(2)
        m2p = (lvals_x01[a] ^ (ones if ca else 0)) & (lvals_x01[b] ^ (ones if cb else 0))
        extra = {}
        for col in [m2p, m2p & m0, m2p & m1] + [m2p & w for w in xs]:
            w = col
            while w:
                p = w.bit_length() - 1
                if p in base01: w ^= base01[p]
                elif p in extra: w ^= extra[p]
                else: extra[p] = w; break
        z = yt
        for p in sorted(base01.keys(), reverse=True):
            if (z >> p) & 1: z ^= base01[p]
        while z:
            p = z.bit_length() - 1
            if p in extra: z ^= extra[p]
            else: break
        if z == 0:
            span_hits += 1
            r = min_quad_rank(ones, xs + [m0, m1, m2p], yt, max_null_enum=12)
            if r is not None and r[0] < best_rk:
                best_rk = r[0]
                print(f"    *** w22 REPLACE-m2 HIT!! rk={r[0]} (tot={3+r[0]} T!) a={a},ca={ca},b={b},cb={cb} ***", flush=True)
                return dict(kind="w22_m2", a=a, ca=ca, b=b, cb=cb, rk=r[0], sol=r)
    print(f"  w22 replace-m2: {n_trials} trials, {span_hits} span hits, best_rk={best_rk} in {time.time()-t0:.1f}s", flush=True)

    # 2. Check 4-internal overwrite shear from (m0, m1, m2):
    # Wait: in formulae.w22, m2 depends on m0! What if we keep (m0, m1) and overwrite m0 -> m0 ^ m3'(x, m1, m2)?
    #Wait: if m2 depends on m0, then erasing m2 needs m0! Let's check:
    #   a = m0(x), b = m1(x, a), c = m2(x, b) [NO a!], a' = a ^ m3'(x, b, c) -> cost = 4 + rk + 0.5!
    # Check if formulae.w22's m0, m1 + a new m2(x, m1) + m3'(x, m1, m2) gives rk=1 (5.5 T)!
    lvals_x1 = precompute_linear_forms(ones, xs + [m1])
    t1 = time.time()
    hits4 = 0
    for trial in range(1500):
        a2 = rng.randrange(1, 1 << (n + 1)); b2 = rng.randrange(1, 1 << (n + 1))
        if a2 == b2: continue
        c2 = (lvals_x1[a2] ^ (ones if rng.randrange(2) else 0)) & (lvals_x1[b2] ^ (ones if rng.randrange(2) else 0))
        base1c = lin_span_and_red(ones, xs + [m1, c2])
        lvals_x1c = lvals_x1 + [v ^ c2 for v in lvals_x1]
        for _ in range(40):
            a3 = rng.randrange(1, 1 << (n + 2)); b3 = rng.randrange(1, 1 << (n + 2))
            if a3 == b3: continue
            ap = m0 ^ ((lvals_x1c[a3] ^ (ones if rng.randrange(2) else 0)) & (lvals_x1c[b3] ^ (ones if rng.randrange(2) else 0)))
            extra = {}
            for col in [ap, ap & m1, ap & c2] + [ap & w for w in xs]:
                w = col
                while w:
                    p = w.bit_length() - 1
                    if p in base1c: w ^= base1c[p]
                    elif p in extra: w ^= extra[p]
                    else: extra[p] = w; break
            z = yt
            for p in sorted(base1c.keys(), reverse=True):
                if (z >> p) & 1: z ^= base1c[p]
            while z:
                p = z.bit_length() - 1
                if p in extra: z ^= extra[p]
                else: break
            if z == 0:
                hits4 += 1
                r = min_quad_rank(ones, xs + [m1, c2, ap], yt, max_null_enum=8)
                if r is not None and r[0] <= 1:
                    print(f"    *** w22 4-INT SHEAR HIT!! rk={r[0]} (tot={4.5+r[0]} T!) ***", flush=True)
                    return dict(kind="w22_4int", rk=r[0], sol=r)
    print(f"  w22 4-int shear (seed m0,m1): 1500x40 trials, {hits4} span hits in {time.time()-t1:.1f}s", flush=True)
    return None


def main():
    v, u13s = load_cache()
    Xs = u13s >> 1; Xhi = Xs >> 1; d = 129 + 2 * v
    h = (4096 + Xhi) // d
    vbits = [(v >> i) & 1 for i in range(6)]
    R18 = 8192 + Xs - 48 * d; s17 = (R18 < 0).astype(np.int64)
    R17 = R18 - (1 - 2 * s17) * 8 * d; s16 = (R17 < 0).astype(np.int64)
    R16 = R17 - (1 - 2 * s16) * 4 * d; s15 = (R16 < 0).astype(np.int64)
    R15 = R16 - (1 - 2 * s15) * 2 * d; s14 = (R15 < 0).astype(np.int64)
    R14 = R15 - (1 - 2 * s14) * d; s13 = (R14 < 0).astype(np.int64)
    w25 = (h >> 3) & 1; w24 = (h >> 2) & 1; w23 = (h >> 1) & 1; w22 = h & 1
    w21 = 1 - s13
    # w20: R13 = R14 - (1 - 2*s13)*(d/2)? Wait: w20 = 1 - s12!
    # Wait: in BM, t=13: R13 = 2*R14 - (1 - 2*s13)*d (wait: R14 was shifted by 14, so at t=13 we add/sub d*2^13).
    # Let's compute s12 using u13s? Wait: u13s = (u >> 13) & ... Let's check what w20 is from u13s!
    # Actually: R14_full = (1<<27) + u - (2*h+1)*d*2^14!
    # At t=13: R13_full = R14_full - (1 - 2*s13)*d*2^13 -> s12 = (R13_full < 0)!
    # Notice u >> 13 is u13s (signed? wait: let's check w20 using formulae.q18!).
    # Wait: u = (u13s << 13) + low13, and (2*h+1)*d*2^14 is a multiple of 2^14, and d*2^13 is a multiple of 2^13!
    # Since low13 in [0, 2^13 - 1], floor(R13_full / 2^13) = (2*R14 + (u13s & 1) - (1-2*s13)*d)?
    # Wait: Xs = u13s >> 1 = u >> 14, so R14 = 8192 + Xs - (2*h+1)*d/2? Let's verify exact w20!
    R13_13 = (16384 + u13s) - (2 * h + 1) * d * 2 - (1 - 2 * s13) * d
    s12 = (R13_13 < 0).astype(np.int64)
    w20 = 1 - s12

    print("=== 1. Verify formulae.w22 and formulae.q18 on m=6 care sets ===", flush=True)
    # w22 inputs: q21, q20, q19, q18, q17, q16, w21 -> v5, v4, v3, v2, v1, v0, w21
    ins_w22 = [vbits[5], vbits[4], vbits[3], vbits[2], vbits[1], vbits[0], w21]
    M_w, ones_w, xs_w, yt_w, ws_w = check_prog("formulae.w22", formulae.w22, ins_w22, w22)

    # q18 inputs: q17, w20, w21, w22, w23, w24, w25 -> v1, w20, w21, w22, w23, w24, w25
    ins_q18 = [vbits[1], w20, w21, w22, w23, w24, w25]
    M_q, ones_q, xs_q, yt_q, ws_q = check_prog("formulae.q18", formulae.q18, ins_q18, vbits[2])

    print("\n=== 2. Exact Grassmannian Gr(4, 7) (11,811 subspaces) check for MC <= 3 ===", flush=True)
    check_grassmannian("HEAD rev w22 (Gr(4,7))", ins_w22, w22, 4)
    check_grassmannian("END restore q18 (Gr(4,7))", ins_q18, vbits[2], 4)

    print("\n=== 3. Attack HEAD rev w22 (6.0 T -> 5.0 / 5.5 T) ===", flush=True)
    search_w22_perturb(ones_w, xs_w, yt_w, ws_w, n_trials=6000)

    print("\n=== 4. Attack END restore q18 (6.5 T -> 5.0 / 5.5 / 6.0 T) ===", flush=True)
    # Seed from shear.py's m0=([0,1,3,5],[4]) and m1=([0,1,2,4,6,7],[5,6])
    def bits_to_mask(lst): return sum(1 << i for i in lst)
    seed_shear = [((bits_to_mask([0, 1, 3, 5]), 0, bits_to_mask([4]), 0),
                   (bits_to_mask([0, 1, 2, 4, 6, 7]), 0, bits_to_mask([5, 6]), 0))]
    # Test A: 1-CCZ overwrite shear (rk<=2 -> 5.5 T!)
    search_overwrite_2wire("q18_1ccz", ones_q, xs_q, yt_q, seed_m0_m1=seed_shear, indep_b=False, n_trials=1500, target_rk=2)
    # Test B: 0-HMR overwrite shear (rk<=3 -> 6.0 T, rk<=2 -> 5.0 T!)
    search_overwrite_2wire("q18_0hmr", ones_q, xs_q, yt_q, seed_m0_m1=None, indep_b=True, n_trials=2000, target_rk=3)


if __name__ == "__main__":
    main()
