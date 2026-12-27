# SPDX-License-Identifier: Apache-2.0
"""Fast search for ultra-compact Q1(1) & Q2(3) and Q1(2) & Q2(2) classifiers for POST and PRE_plus2!"""
import numpy as np, random
from newproj import signals
from scale import projection
from class_opt import one_product
from prefix import solve

k, pre, post = signals()
aux = one_product([w[:63] for w in pre], np.arange(1, 64) > 3)
fi = one_product([w[:63] for w in pre], (k[:63] != 9).astype(int))
pre_plus2 = pre + [projection(pre, aux), projection(pre, fi)]
target = (k >= 8).astype(int)

def pack(a):
    return int.from_bytes(np.packbits(np.asarray(a, dtype=np.uint8), bitorder='little'), 'little')

def search_q1_1(name, bits, y, n_trials=4000, n_q2=4000):
    """Search Q1(1) = A ^ (L & R) that is 1 on all 63 ones and minimizes surviving zeros!
    Notice: on L=0, A must be 1 on ones_0 and can be forced 0 on up to (n+1 - |ones_0|) zeros_0!
    On L=1, A^R must be 1 on ones_1 and can be forced 0 on up to (n+1 - |ones_1|) zeros_1!
    """
    b = [pack(c) for c in bits]
    n = len(b); y_m = pack(y); one = (1 << len(y)) - 1; zeros = one ^ y_m
    ones_idx = [i for i in range(len(y)) if y[i]]
    zeros_idx = [i for i in range(len(y)) if not y[i]]
    rng = random.Random(12345)
    top = []
    hits_q1 = 0
    for t in range(n_trials):
        w = rng.getrandbits(n)
        if not w: continue
        L = 0
        for i in range(n):
            if w >> i & 1: L ^= b[i]
        o1 = [i for i in ones_idx if (L >> i) & 1]
        o0 = [i for i in ones_idx if not ((L >> i) & 1)]
        if len(o0) > n or len(o1) > n: continue
        z0 = [i for i in zeros_idx if not ((L >> i) & 1)]
        z1 = [i for i in zeros_idx if (L >> i) & 1]
        # Pick random zeros to force to 0 up to capacity (n - |o|)
        sel0 = o0 + rng.sample(z0, min(len(z0), max(0, n - len(o0))))
        sel1 = o1 + rng.sample(z1, min(len(z1), max(0, n - len(o1))))
        m0 = sum(1 << i for i in sel0)
        m1 = sum(1 << i for i in sel1)
        b0 = solve([one & m0] + [v & m0 for v in b], y_m & m0)
        if b0 is None: continue
        b1 = solve([one & m1] + [v & m1 for v in b], y_m & m1)
        if b1 is None: continue
        hits_q1 += 1
        # Eval q1 = A0 on ~L, A1 on L:
        a0 = one if (b0 & 1) else 0
        a1 = one if (b1 & 1) else 0
        for i in range(n):
            if b0 >> (i + 1) & 1: a0 ^= b[i]
            if b1 >> (i + 1) & 1: a1 ^= b[i]
        q1 = (a0 & (one ^ L)) | (a1 & L)
        assert (q1 & y_m) == y_m
        rem = (q1 & zeros).bit_count()
        if len(top) < 6 or rem < top[-1][0]:
            top.append((rem, w, b0, b1, q1))
            top.sort(key=lambda x: x[0])
            top = top[:6]
    print(f'{name:10s}: Q1(1) valid={hits_q1}/{n_trials}, best rem zeros={[x[0] for x in top]}', flush=True)
    for rem, w, b0, b1, q1 in top[:3]:
        for r2 in (3, 4):
            found = False
            for t in range(n_q2):
                Ls2 = []
                for _ in range(r2):
                    m = rng.getrandbits(n)
                    v = one if rng.getrandbits(1) else 0
                    for i in range(n):
                        if m >> i & 1: v ^= b[i]
                    Ls2.append(v)
                cols2 = [one & q1] + [c & q1 for c in b] + [(L & c) & q1 for L in Ls2 for c in b]
                sol2 = solve(cols2, y_m)
                if sol2 is not None:
                    print(f'  >>> {name} FOUND Q1(1) & Q2({r2}) (rem={rem}, trial={t})! Total prods={1+r2}!', flush=True)
                    found = True; break
            if found: break

search_q1_1('POST', post, target, n_trials=4000, n_q2=2000)
search_q1_1('PRE_plus2', pre_plus2, target, n_trials=4000, n_q2=2000)
