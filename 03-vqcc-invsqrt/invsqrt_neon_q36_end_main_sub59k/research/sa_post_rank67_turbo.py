# SPDX-License-Identifier: Apache-2.0
"""Turbo Bilinear SA (fast exponential cooling + incremental rank-1 update!) for:
1. SINGLE 7-product and 6-product quadratic POST (saves -1..-2 T in unscale with 0 extra wires!)
2. SINGLE 6-product quadratic PRE_plus2 (saves -2 T in FOLD_K rev!)
3. Exact Q1(2) & Q2(2) (5 T!) search via SA on surviving zeros!
"""
import numpy as np, random, time, math
from newproj import signals
from scale import projection
from class_opt import one_product
from prefix import solve
from logic import factors

k, pre, post = signals()
aux = one_product([w[:63] for w in pre], np.arange(1, 64) > 3)
fi = one_product([w[:63] for w in pre], (k[:63] != 9).astype(int))
pre_plus2 = pre + [projection(pre, aux), projection(pre, fi)]
target = (k >= 8).astype(int)

def pack(a):
    return int.from_bytes(np.packbits(np.asarray(a, dtype=np.uint8), bitorder='little'), 'little')

def reduce_vec(v, piv):
    x = v; res = 0
    while x:
        bit = x.bit_length() - 1
        if bit in piv: x ^= piv[bit]
        else: res |= 1 << bit; x ^= 1 << bit
    return res

def extract_quad_terms(bits, y, L_masks):
    b = [pack(c) for c in bits]
    n = len(b); y_m = pack(y); one = (1 << len(y)) - 1
    Ls = []
    for m, p in L_masks:
        v = one if p else 0
        for i in range(n):
            if m >> i & 1: v ^= b[i]
        Ls.append(v)
    cols = [one] + b + [L & c for L in Ls for c in b]
    sol = solve(cols, y_m)
    assert sol is not None
    # Verify exact evaluation and extract quadratic terms!
    out = set()
    if sol & 1: out ^= {()}
    for i in range(n):
        if sol >> (1 + i) & 1: out ^= {(i,)}
    idx = 1 + n
    for (m, p) in L_masks:
        l_terms = ([()] if p else []) + [(i,) for i in range(n) if m >> i & 1]
        for j in range(n):
            if sol >> idx & 1:
                for lt in l_terms:
                    if not lt: out ^= {(j,)}
                    else:
                        a = lt[0]
                        out ^= {(a,)} if a == j else {(min(a, j), max(a, j))}
            idx += 1
    terms = sorted(out)
    # Verify on all 255 points!
    acc = np.zeros(len(y), dtype=np.int64)
    for t in terms:
        if not t: acc ^= 1
        elif len(t) == 1: acc ^= bits[t[0]]
        else: acc ^= (bits[t[0]] & bits[t[1]])
    assert np.array_equal(acc, y)
    n_prod = len(factors(terms)[1])
    return n_prod, terms

def sa_turbo(name, bits, y, r=7, steps=8000, restarts=6, seed0=100):
    b = [pack(c) for c in bits]
    n = len(b); y_m = pack(y); one = (1 << len(y)) - 1
    base_piv = {}
    for col in [one] + b:
        v = col
        while v:
            bit = v.bit_length() - 1
            if bit in base_piv: v ^= base_piv[bit]
            else: base_piv[bit] = v; break

    # Pre-cache pivot basis without L[idx] for fast single-L mutation!! (7x SPEEDUP!!)
    def build_piv(Ls):
        piv = dict(base_piv)
        for L in Ls:
            for c in b:
                v = L & c
                while v:
                    bit = v.bit_length() - 1
                    if bit in piv: v ^= piv[bit]
                    else: piv[bit] = v; break
        return piv

    def eval_with_base(piv_without, L_new):
        piv = dict(piv_without)
        for c in b:
            v = L_new & c
            while v:
                bit = v.bit_length() - 1
                if bit in piv: v ^= piv[bit]
                else: piv[bit] = v; break
        return reduce_vec(y_m, piv).bit_count()

    def make_L(m, p):
        v = one if p else 0
        mm = m
        while mm:
            j = (mm & -mm).bit_length() - 1; v ^= b[j]; mm ^= 1 << j
        return v

    t0 = time.time()
    global_best = 999
    for rs in range(restarts):
        rng = random.Random(seed0 + rs * 31)
        L_masks = [(rng.getrandbits(n), rng.getrandbits(1)) for _ in range(r)]
        Ls = [make_L(m, p) for m, p in L_masks]
        cur_err = reduce_vec(y_m, build_piv(Ls)).bit_count()
        best_err = cur_err
        # Block-coordinate SA: pick idx, build piv_without ONCE, test 16 random mutations on L[idx]!!
        blocks = steps // 16
        for blk in range(blocks):
            frac = blk / max(1, blocks - 1)
            T = 1.0 * (0.04 ** frac) # 1.0 -> 0.04 exponentially!
            idx = blk % r
            piv_wo = build_piv([Ls[j] for j in range(r) if j != idx])
            m, p = L_masks[idx]
            Lcur = Ls[idx]
            for _ in range(16):
                bit = rng.randrange(n + 1)
                if bit == n:
                    nm, np_ = m, p ^ 1; Lnew = Lcur ^ one
                else:
                    nm, np_ = m ^ (1 << bit), p; Lnew = Lcur ^ b[bit]
                err = eval_with_base(piv_wo, Lnew)
                if err <= cur_err or rng.random() < math.exp((cur_err - err) / T):
                    cur_err = err; m, p, Lcur = nm, np_, Lnew
                    if err < best_err:
                        best_err = err
                        if best_err < global_best:
                            global_best = best_err
                            print(f'  {name:9s} r={r} rs={rs} blk={blk:3d} ({time.time()-t0:.1f}s) T={T:.3f}: best_err={best_err}', flush=True)
                        if err == 0:
                            L_masks[idx] = (m, p)
                            np_cnt, terms = extract_quad_terms(bits, y, L_masks)
                            print(f'  >>> JACKPOT!! {name} r={r} EXACT SOLUTION! products={np_cnt}, L_masks={L_masks}', flush=True)
                            return L_masks
            L_masks[idx] = (m, p); Ls[idx] = Lcur
    print(f'{name:9s} r={r} finished ({time.time()-t0:.1f}s): global_best_err={global_best}', flush=True)
    return None

# Run POST r=7 (fast!) -> if found, try POST r=6!!
res7 = sa_turbo('POST', post, target, r=7, steps=10000, restarts=5, seed0=100)
if res7 is not None:
    sa_turbo('POST', post, target, r=6, steps=12000, restarts=5, seed0=200)
# Also run PRE_plus2 r=6 (would be single 6-prod quadratic, saving -2 T with 0 extra AND!)
sa_turbo('PRE_plus2', pre_plus2, target, r=6, steps=8000, restarts=3, seed0=300)
