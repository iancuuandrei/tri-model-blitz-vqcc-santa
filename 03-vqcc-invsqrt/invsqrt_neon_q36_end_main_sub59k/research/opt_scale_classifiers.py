# SPDX-License-Identifier: Apache-2.0
"""Test C: Find absolute min-Toffoli classifiers for PRE and POST (target: 5-6 T each!)."""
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

def search_conj(name, bits, y, n_q1=12000, n_q2=8000):
    b = [pack(c) for c in bits]
    n = len(b)
    y_m = pack(y)
    one = (1 << len(y)) - 1
    zeros = one ^ y_m
    ones_idx = [i for i in range(len(y)) if y[i]]
    zeros_idx = [i for i in range(len(y)) if not y[i]]
    rng = random.Random(2026)

    # Search Q1(2) that minimizes surviving zeros!
    top_q1 = [] # list of (rem, Ls_masks, q1)
    for t in range(n_q1):
        Ls = []; Lmasks = []
        for _ in range(2):
            m = rng.getrandbits(n)
            v = 0
            for i in range(n):
                if m >> i & 1: v ^= b[i]
            p = rng.getrandbits(1)
            if p: v ^= one
            Ls.append(v); Lmasks.append((m, p))
        cols = [one] + b + [L & c for L in Ls for c in b]
        nz = min(len(zeros_idx), len(cols) - 63 - 2)
        sel_z = rng.sample(zeros_idx, nz)
        mask_sel = sum(1 << i for i in ones_idx + sel_z)
        sol = solve([c & mask_sel for c in cols], y_m)
        if sol is None: continue
        q1 = 0
        for j, c in enumerate(cols):
            if sol >> j & 1: q1 ^= c
        rem = (q1 & zeros).bit_count()
        if len(top_q1) < 5 or rem < top_q1[-1][0]:
            top_q1.append((rem, Lmasks, sol, q1))
            top_q1.sort(key=lambda x: x[0])
            top_q1 = top_q1[:5]
    print(f'{name} top Q1(2) surviving zeros: {[x[0] for x in top_q1]}', flush=True)

    # For each top Q1(2), try Q2(2) and Q2(3), AND try 3-way Q1(2) & Q2(1_or_2) & Q3(1_or_2)!
    for rem, Lmasks, sol1, q1 in top_q1[:3]:
        for r2 in (2, 3):
            found = False
            for t in range(n_q2):
                Ls2 = []
                for _ in range(r2):
                    m = rng.getrandbits(n)
                    v = 0
                    for i in range(n):
                        if m >> i & 1: v ^= b[i]
                    if rng.getrandbits(1): v ^= one
                    Ls2.append(v)
                cols2 = [one & q1] + [c & q1 for c in b] + [(L & c) & q1 for L in Ls2 for c in b]
                sol2 = solve(cols2, y_m)
                if sol2 is not None:
                    print(f'  {name} rem={rem}: FOUND Q1(2) & Q2({r2}) at trial {t}! (prods={2+r2}, +1 AND={3+r2})', flush=True)
                    found = True
                    break
            if found: break

    # Also test: what if Q1 is 1-product using 2 extra features, OR Q1(2) & Q2(2) where Q2 kills down to <= 15 zeros -> Q3(1)?
    # Check Q1(2) -> Q2(2) killing zeros -> Q3(1) (only 1 product for Q3? Wait: 63 + 10 = 73 vs 61 cols!)
    # Wait: what if we FLIP polarity: target_not = zeros (192 ones, 63 zeros)? No, 192 > 63.
    # What about Q = A ^ L1*R1 ^ L2*R2 ^ (L1&L2)*R3? Wait: with 1 temp t = L1 & R1, we can compute Q(x, t)!
    # Check: fix 2 temps t1 = L1&R1, t2 = L2&R2 -> that's 2 T; then quadratic in (x, t1, t2) with 3 products -> 5 T total!
    # Wait: 2 temps + 3 products only has 1 + (n+2) + 3*(n+2) = 4n + 9 = 129 < 255 linear unknowns!
    # So Q1(2) & Q2(3) = 5 products + 1 AND = 6 T is ALREADY close to the information-theoretic floor (~5 T)!
    # Let's ALSO test Q1(3) & Q2(2) (= 5 products + 1 AND = 6 T!!)!
    top_q1_3 = []
    for t in range(3000):
        Ls = []
        for _ in range(3):
            m = rng.getrandbits(n)
            v = 0
            for i in range(n):
                if m >> i & 1: v ^= b[i]
            if rng.getrandbits(1): v ^= one
            Ls.append(v)
        cols = [one] + b + [L & c for L in Ls for c in b]
        nz = min(len(zeros_idx), len(cols) - 63 - 2)
        sel_z = rng.sample(zeros_idx, nz)
        mask_sel = sum(1 << i for i in ones_idx + sel_z)
        sol = solve([c & mask_sel for c in cols], y_m)
        if sol is None: continue
        q1 = 0
        for j, c in enumerate(cols):
            if sol >> j & 1: q1 ^= c
        rem = (q1 & zeros).bit_count()
        if len(top_q1_3) < 3 or rem < top_q1_3[-1][0]:
            top_q1_3.append((rem, q1))
            top_q1_3.sort(key=lambda x: x[0])
            top_q1_3 = top_q1_3[:3]
    print(f'{name} top Q1(3) surviving zeros: {[x[0] for x in top_q1_3]}', flush=True)
    for rem, q1 in top_q1_3:
        for t in range(4000):
            Ls2 = []
            for _ in range(2):
                m = rng.getrandbits(n)
                v = 0
                for i in range(n):
                    if m >> i & 1: v ^= b[i]
                if rng.getrandbits(1): v ^= one
                Ls2.append(v)
            cols2 = [one & q1] + [c & q1 for c in b] + [(L & c) & q1 for L in Ls2 for c in b]
            sol2 = solve(cols2, y_m)
            if sol2 is not None:
                print(f'  {name} Q1(3) rem={rem}: FOUND Q1(3) & Q2(2) at trial {t}! (prods=5, +1 AND=6)', flush=True)
                break

search_conj('POST', post, target, n_q1=6000, n_q2=4000)
search_conj('PRE_plus2', pre_plus2, target, n_q1=6000, n_q2=4000)
