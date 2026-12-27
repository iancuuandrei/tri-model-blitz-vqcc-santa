# SPDX-License-Identifier: Apache-2.0
"""Find a clean, compact, deterministic witness for PRE_plus1 = Q1(2) & Q2(3) (saves -2.00 T in FOLD_K rev!)
AND test it in Tape(36) to verify exact 3-free-wire fit and exact 0-error on all 255 inputs!
"""
import numpy as np, random, time
from newproj import signals
from scale import projection
from class_opt import one_product
from prefix import solve
from logic import factors

k, pre, post = signals()
aux = one_product([w[:63] for w in pre], np.arange(1, 64) > 3)
pre_plus1 = pre + [projection(pre, aux)]
target = (k >= 8).astype(int)

def pack(a):
    return int.from_bytes(np.packbits(np.asarray(a, dtype=np.uint8), bitorder='little'), 'little')

def terms_from_Ls(bits, L_masks, sol):
    n = len(bits)
    out = set()
    if sol & 1: out ^= {()}
    for i in range(n):
        if sol >> (1 + i) & 1: out ^= {(i,)}
    idx = 1 + n
    for m, p in L_masks:
        l_terms = ([()] if p else []) + [(i,) for i in range(n) if m >> i & 1]
        for j in range(n):
            if sol >> idx & 1:
                for lt in l_terms:
                    if not lt: out ^= {(j,)}
                    else:
                        a = lt[0]
                        out ^= {(a,)} if a == j else {(min(a, j), max(a, j))}
            idx += 1
    return sorted(out)

def eval_terms(bits, terms):
    acc = np.zeros_like(bits[0])
    for t in terms:
        if not t: acc ^= 1
        elif len(t) == 1: acc ^= bits[t[0]]
        else: acc ^= (bits[t[0]] & bits[t[1]])
    return acc

def find_pre_conj(bits, y, r1=2, r2=3, n_q1=12000, n_q2=6000, seed=2026):
    b = [pack(c) for c in bits]
    n = len(b); y_m = pack(y); one = (1 << len(y)) - 1; zeros = one ^ y_m
    ones_idx = [i for i in range(len(y)) if y[i]]
    zeros_idx = [i for i in range(len(y)) if not y[i]]
    rng = random.Random(seed)
    t0 = time.time()
    top = []
    for t in range(n_q1):
        Lm = []; Ls = []
        for _ in range(r1):
            m = rng.getrandbits(n); p = rng.getrandbits(1)
            v = one if p else 0
            for i in range(n):
                if m >> i & 1: v ^= b[i]
            Lm.append((m, p)); Ls.append(v)
        cols = [one] + b + [L & c for L in Ls for c in b]
        nz = min(len(zeros_idx), len(cols) - 63 - 3)
        sel = rng.sample(zeros_idx, nz)
        msel = sum(1 << i for i in ones_idx + sel)
        sol = solve([c & msel for c in cols], y_m)
        if sol is None: continue
        q1 = 0
        for j, c in enumerate(cols):
            if sol >> j & 1: q1 ^= c
        rem = (q1 & zeros).bit_count()
        if len(top) < 10 or rem < top[-1][0]:
            top.append((rem, Lm, sol, q1, sel))
            top.sort(key=lambda x: x[0])
            top = top[:10]
    print(f'PRE_plus1 (n={n}) top Q1({r1}) rem zeros: {[x[0] for x in top]} ({time.time()-t0:.1f}s)', flush=True)
    for rem, Lm1, sol1, q1, sel1 in top:
        for t in range(n_q2):
            Lm2 = []; Ls2 = []
            for _ in range(r2):
                m = rng.getrandbits(n); p = rng.getrandbits(1)
                v = one if p else 0
                for i in range(n):
                    if m >> i & 1: v ^= b[i]
                Lm2.append((m, p)); Ls2.append(v)
            cols2 = [one & q1] + [c & q1 for c in b] + [(L & c) & q1 for L in Ls2 for c in b]
            sol2 = solve(cols2, y_m)
            if sol2 is not None:
                t1 = terms_from_Ls(bits, Lm1, sol1)
                t2 = terms_from_Ls(bits, Lm2, sol2)
                e1 = eval_terms(bits, t1)
                e2 = eval_terms(bits, t2)
                assert np.array_equal(e1 & e2, y)
                p1 = len(factors(t1)[1]); p2 = len(factors(t2)[1])
                print(f'>>> FOUND PRE_plus1 Q1({p1}) & Q2({p2}) (rem={rem}, trial={t}, total {time.time()-t0:.1f}s)!', flush=True)
                print(f'  Lm1 = {Lm1}')
                print(f'  sel1 = {sel1}')
                print(f'  Lm2 = {Lm2}')
                return (Lm1, sel1, Lm2, t1, t2)
    print('Not found! Try higher n_q1 or PRE_plus2!', flush=True)
    return None

find_pre_conj(pre_plus1, target, r1=2, r2=3, n_q1=15000, n_q2=6000, seed=2026)
