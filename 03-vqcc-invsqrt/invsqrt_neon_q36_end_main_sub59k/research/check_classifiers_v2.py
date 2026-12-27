# SPDX-License-Identifier: Apache-2.0
"""Optimize PRE and POST classifiers (8 T -> 5-6 T) via low-rank quadratic alternating min & conjunctions."""
import numpy as np, random
from itertools import combinations
from newproj import signals, rank2
from scale import projection
from class_opt import one_product
from prefix import solve

k, pre, post = signals()
aux = one_product([w[:63] for w in pre], np.arange(1, 64) > 3)
fi = one_product([w[:63] for w in pre], (k[:63] != 9).astype(int))
pre_full = pre + [projection(pre, aux)]
pre_plus2 = pre_full + [projection(pre, fi)]
target = (k >= 8).astype(int)

def pack(a):
    return int.from_bytes(np.packbits(np.asarray(a, dtype=np.uint8), bitorder='little'), 'little')

def eval_quad_nullspace(name, bits, y, n_steps=5000):
    """Find a quadratic form over ALL n variables, then iteratively reduce skew-symmetric rank in the nullspace!"""
    b = [pack(c) for c in bits]
    n = len(b)
    y_m = pack(y)
    one = (1 << len(y)) - 1
    pairs = list(combinations(range(n), 2))
    cols = [one] + b + [b[i] & b[j] for i, j in pairs]
    # Build reduced row echelon form over GF(2) to get ONE particular solution + full nullspace basis!
    # Wait: cols has M = 1 + n + n*(n-1)/2 columns, each a 255-bit integer.
    # Let's find pivot columns and free columns!
    pivots = {} # bit -> (val, mask_in_cols)
    nulls = []
    for idx, col in enumerate(cols):
        v = col
        m = 1 << idx
        while v:
            bit = v.bit_length() - 1
            if bit not in pivots:
                pivots[bit] = (v, m)
                break
            pv, pm = pivots[bit]
            v ^= pv; m ^= pm
        else:
            nulls.append(m)
    # Solve for y_m
    v = y_m; sol = 0
    while v:
        bit = v.bit_length() - 1
        assert bit in pivots, f'{name} unsolvable!'
        pv, pm = pivots[bit]
        v ^= pv; sol ^= pm
    # Convert mask to skew-symmetric adjacency rows (n ints of n bits)
    base_off = 1 + n
    def mask_to_adj(mask):
        adj = [0] * n
        q = mask >> base_off
        while q:
            lsb = q & -q
            j = lsb.bit_length() - 1
            u, w = pairs[j]
            adj[u] |= 1 << w; adj[w] |= 1 << u
            q ^= lsb
        return adj
    def adj_rank2(adj):
        lead = {}
        for v in adj:
            while v:
                b_ = v.bit_length()
                if b_ not in lead: lead[b_] = v; break
                v ^= lead[b_]
        return len(lead) // 2

    null_adjs = [mask_to_adj(m) for m in nulls]
    # Keep only nullspace vectors with nonzero quadratic part
    null_adjs = [a for a in null_adjs if any(a)]
    print(f'{name}: n={n}, total_cols={len(cols)}, quad_nullspace_dim={len(null_adjs)}', flush=True)

    # Greedy + simulated annealing rank reduction!
    rng = random.Random(42)
    cur = mask_to_adj(sol)
    cur_r = adj_rank2(cur)
    best_r = cur_r
    best_adj = cur[:]
    print(f'  initial rank/2 = {cur_r}', flush=True)

    # Also test random linear combinations of null_adjs to find a low-rank start, then coordinate descent!
    # Even better: we want a low-rank matrix A = cur + sum c_k N_k!
    # Notice: A has rank <= 2*r iff there exists a subspace W of dim (n - 2*r) such that A*w = 0 for all w in W!
    # Wait: for a FIXED vector w in GF(2)^n, A*w = 0 is ONLY n linear equations in the len(null_adjs) unknowns c_k!
    # FOR POST: n = 30, len(null_adjs) = 211!!
    # So we can force A*w_1 = 0, A*w_2 = 0, ..., A*w_d = 0 simultaneously!!
    # Wait: each w_i adds <= (n - i) independent linear equations (because A is skew-symmetric: w_i^T A w_j = -w_j^T A w_i and w_i^T A w_i = 0)!
    # COUNT THE EQUATIONS FOR A KERNEL OF DIMENSION d (RANK = n - d):
    #   d kernel vectors w_1..w_d impose d*n - d*(d+1)/2 equations!!
    #   For POST (n=30, null_dim=211):
    #     d = 10 (rank <= 20 -> 10 prods): 300 - 55 = 245 > 211
    #     d = 8  (rank <= 22 -> 11 prods): 240 - 36 = 204 <= 211 -> ALWAYS HAS A SOLUTION!
    #     Wait: if we also choose w_i in the image / try random subspaces of dim d:
    #     For d = 16 (rank <= 14 -> 7 prods!): 16*30 - 136 = 344 vs 211.
    #     Wait: why did newproj.py get rank 16 (8 prods) with 22 coords? Because 22 coords = kernel dim 8 (rank <= 22 -> 8 prods by lucky drop of 6)!
    # Try greedy single/pair null-vector flips + random subspace projection!
    for trial in range(10):
        # Random starting point in nullspace
        cur = mask_to_adj(sol)
        for na in null_adjs:
            if rng.getrandbits(1):
                for i in range(n): cur[i] ^= na[i]
        cur_r = adj_rank2(cur)
        # Coordinate descent + 2-opt!
        for it in range(n_steps):
            idx = rng.randrange(len(null_adjs))
            na = null_adjs[idx]
            nxt = [cur[i] ^ na[i] for i in range(n)]
            nr = adj_rank2(nxt)
            if nr <= cur_r:
                cur = nxt; cur_r = nr
                if cur_r < best_r:
                    best_r = cur_r; best_adj = cur[:]
                    print(f'  trial {trial} it {it}: NEW BEST rank/2 = {best_r}!', flush=True)
        if best_r <= 5:
            break
    print(f'{name}: best quadratic products = {best_r}', flush=True)

# Also test Q1(2) & Q2(2) and 3-way Q1 & Q2 & Q3!
def test_3way(name, bits, y):
    b = [pack(c) for c in bits]
    n = len(b)
    y_m = pack(y)
    one = (1 << len(y)) - 1
    zeros = one ^ y_m
    rng = random.Random(77)
    # Try 1-product Q1 that equals 1 on ALL 63 ones? Wait: 1 product has 1 + n + n = 2n+1 cols!
    # For POST (n=30), 2n+1 = 61 < 63! Wait: what if we include 1 extra variable or try r1=2?
    # What about Q1 = (1 ^ L1) | (1 ^ L2) = 1 ^ (L1 & L2) where L1&L2 = 0 on all 63 ones?!
    # No: for Q1 = 1 on all 63 ones, L1&L2 = 0 means every 1 has L1=0 OR L2=0!
    # Pick random split of the 63 ones into S1 (size 30) and S2 (size 33):
    # Wait: in GF(2)^30, ANY 29 points have a nonzero hyperplane L1(x) = 0 (passing through origin + constant)!
    # Actually 30 affine params (31 bits -> 30 points ALWAYS have a nonzero affine form L1(x)=0!).
    # Wait: 30 + 30 = 60 < 63 (3 points left over!).
    # What if 2 hyperplanes cover 60 ones -> no, 31 bits => 30 points -> 30 + 30 = 60, only misses 3 ones!
    # What about Q1 = A ^ L1*R1 with n=30? Check actual rank of 63 ones + 2 products -> leaves <= 55 zeros -> then Q2(1) kills half -> leaves <= 20 zeros -> then Q3(1)!
    # Wait: let's test Q1(2) -> Q2(2) with MORE trials (search for Q1(2) that leaves <= 35 zeros)!
    ones_idx = [i for i in range(len(y)) if y[i]]
    zeros_idx = [i for i in range(len(y)) if not y[i]]
    best_q1 = (999, None)
    for t in range(4000):
        Ls = []
        for _ in range(2):
            m = rng.getrandbits(n)
            v = 0
            for i in range(n):
                if m >> i & 1: v ^= b[i]
            if rng.getrandbits(1): v ^= one
            Ls.append(v)
        cols = [one] + b + [L & c for L in Ls for c in b]
        # Force all 63 ones to 1 and as many zeros as possible (up to len(cols)-63-3) to 0
        nz = min(len(zeros_idx), len(cols) - 63 - 2)
        sel_z = rng.sample(zeros_idx, nz)
        mask_sel = sum(1 << i for i in ones_idx + sel_z)
        sol = solve([c & mask_sel for c in cols], y_m)
        if sol is None: continue
        q1 = 0
        for j, c in enumerate(cols):
            if sol >> j & 1: q1 ^= c
        rem = (q1 & zeros).bit_count()
        if rem < best_q1[0]:
            best_q1 = (rem, q1)
    rem, q1 = best_q1
    print(f'{name} Q1(2): best surviving zeros = {rem} (total={63+rem})', flush=True)
    # On surviving points (q1), test Q2(2) directly!
    for r2 in (2, 3):
        for t in range(5000):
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
                print(f'  -> {name} FOUND Q1(2) & Q2({r2}) at trial {t}! (sum={2+r2}, +1 AND={3+r2})', flush=True)
                break
        else:
            print(f'  -> {name} Q1(2) & Q2({r2}) not found', flush=True)

test_3way('POST', post, target)
test_3way('PRE_plus2', pre_plus2, target)
eval_quad_nullspace('POST', post, target, n_steps=3000)
eval_quad_nullspace('PRE_plus2', pre_plus2, target, n_steps=3000)
