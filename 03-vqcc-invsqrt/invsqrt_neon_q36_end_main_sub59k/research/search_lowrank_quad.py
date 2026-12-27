# SPDX-License-Identifier: Apache-2.0
"""Search for rank<=14 (7 prods!) or rank<=12 (6 prods!) SINGLE quadratic classifiers for POST and PRE+2!
Uses exact GF(2) nullspace enumeration at dim=22 (128 solutions per projection!) + simulated annealing on rank!
"""
import numpy as np, random, time
from itertools import combinations
from newproj import signals, rank2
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

def solve_with_nullspace(cols, target_vec):
    """Return (particular_sol, null_basis) for cols @ x = target_vec over GF(2)."""
    m = len(cols)
    # Augmented elimination: track combination of columns
    piv = {} # bit -> (val, comb)
    nulls = []
    for j, col in enumerate(cols):
        v = col
        comb = 1 << j
        while v:
            b = v.bit_length() - 1
            if b in piv:
                pv, pc = piv[b]
                v ^= pv; comb ^= pc
            else:
                piv[b] = (v, comb)
                break
        else:
            nulls.append(comb)
    # Solve for target_vec
    v = target_vec; sol = 0
    while v:
        b = v.bit_length() - 1
        if b not in piv:
            return None, None
        pv, pc = piv[b]
        v ^= pv; sol ^= pc
    return sol, nulls

def search_lowrank(name, bits, y, dim=22, n_proj=2000):
    b = [pack(c) for c in bits]
    n = len(b); y_m = pack(y); one = (1 << len(y)) - 1
    base = [one] + b
    nb = len(base)
    rng = random.Random(2026)
    best = 99
    best_info = None
    t0 = time.time()
    for trial in range(n_proj):
        masks = [rng.getrandbits(n) for _ in range(dim)]
        proj = []
        for m in masks:
            a = 0
            mm = m
            while mm:
                j = (mm & -mm).bit_length() - 1; a ^= b[j]; mm ^= 1 << j
            proj.append(a)
        cols = base + [u & w for u, w in combinations(proj, 2)]
        sol, nulls = solve_with_nullspace(cols, y_m)
        if sol is None: continue
        # Restrict to quadratic part (shift right by nb)
        q0 = sol >> nb
        qnull = [nv >> nb for nv in nulls if (nv >> nb) != 0]
        # Enumerate up to 256 linear combos of qnull (usually len(qnull) <= 7 -> 128!)
        k_n = min(len(qnull), 8)
        cur = q0
        # Gray code walk over all 2^k_n solutions!
        for step in range(1 << k_n):
            if step > 0:
                bit = (step & -step).bit_length() - 1
                cur ^= qnull[bit]
            r = rank2(cur, dim)
            if r < best:
                best = r
                best_info = (masks, cur)
                print(f'  {name:10s} trial={trial:4d} ({time.time()-t0:.1f}s) dim={dim} null={len(qnull)}: NEW BEST = {r} products!!', flush=True)
                if r <= 6: return best, best_info
    print(f'{name:10s} finished {n_proj} trials ({time.time()-t0:.1f}s): best = {best} products', flush=True)
    return best, best_info

# First test dim=22 on POST (n=30 -> 31 + 231 = 262 -> null dim ~7 -> 128 solutions/trial!)
search_lowrank('POST', post, target, dim=22, n_proj=1500)
# Also test dim=22 on PRE_plus2 (n=28 -> 29 + 231 = 260 -> null dim ~5 -> 32 solutions/trial!)
search_lowrank('PRE_plus2', pre_plus2, target, dim=22, n_proj=1500)
