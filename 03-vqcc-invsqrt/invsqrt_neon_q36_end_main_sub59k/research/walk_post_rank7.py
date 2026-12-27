# SPDX-License-Identifier: Apache-2.0
"""Markov walk on rank-16 (8-product) exact solutions of POST hunting rank<=14 (7-product)!
Starts at #44's POST (rank 16 -> 14-dim kernel), picks random 8-dim subspaces of ker(M) (dim=22 quotient -> 128 exact solutions!),
and walks among rank-16 neighbors searching for rank <= 14 (7 products -> -1.00 T in unscale with 0 extra wires!).
"""
import numpy as np, random, time
from itertools import combinations
from newproj import signals, rank2
from scale import POST, quadratic
from logic import factors

k, pre, post = signals()
target = (k >= 8).astype(int)

def pack(a):
    return int.from_bytes(np.packbits(np.asarray(a, dtype=np.uint8), bitorder='little'), 'little')

b = [pack(c) for c in post]
n = len(b); y_m = pack(target); one = (1 << len(target)) - 1
base = [one] + b; nb = len(base)

def mat_from_terms(terms, n):
    A = [0] * n
    for t in terms:
        if len(t) == 2:
            i, j = t
            A[i] ^= 1 << j; A[j] ^= 1 << i
    return A

def mat_rank_and_ker(A, n):
    # Return (rank, kernel_basis) of n x n GF(2) matrix A (rows as ints).
    # Augment row i with (1 << i) to track row operations; actually kernel is right nullspace,
    # and since A is symmetric (skew-sym over GF(2)), right nullspace == left nullspace!
    piv = {}
    ker = []
    for i in range(n):
        v = A[i]; comb = 1 << i
        while v:
            bit = v.bit_length() - 1
            if bit in piv:
                pv, pc = piv[bit]
                v ^= pv; comb ^= pc
            else:
                piv[bit] = (v, comb); break
        else:
            ker.append(comb)
    return len(piv), ker

def solve_with_null(cols, tgt):
    piv = {}; nulls = []
    for j, col in enumerate(cols):
        v = col; comb = 1 << j
        while v:
            bit = v.bit_length() - 1
            if bit in piv:
                pv, pc = piv[bit]; v ^= pv; comb ^= pc
            else:
                piv[bit] = (v, comb); break
        else:
            nulls.append(comb)
    v = tgt; sol = 0
    while v:
        bit = v.bit_length() - 1
        if bit not in piv: return None, None
        pv, pc = piv[bit]; v ^= pv; sol ^= pc
    return sol, nulls

def quotient_basis(ker_sub, n):
    """Given s linearly independent kernel vectors (each an n-bit mask), return (n-s) linear forms
    (each an n-bit mask) orthogonal to ker_sub!"""
    # Solve H x = 0 where rows of H are ker_sub!
    piv = {}
    for row in ker_sub:
        v = row
        while v:
            bit = v.bit_length() - 1
            if bit in piv: v ^= piv[bit]
            else: piv[bit] = v; break
    piv_bits = set(piv.keys())
    free_bits = [i for i in range(n) if i not in piv_bits]
    forms = []
    # For each free bit f, construct vector with bit f = 1 and pivot bits set to satisfy H x = 0:
    # Sort piv_bits ascending so back-sub works? Wait: piv[bit] has MSB = bit!
    # So iterate piv_bits in increasing order!
    sorted_p = sorted(piv_bits)
    for f in free_bits:
        x = 1 << f
        for pb in sorted_p:
            if (piv[pb] & x).bit_count() & 1:
                x |= 1 << pb
        for row in ker_sub:
            assert (row & x).bit_count() % 2 == 0
        forms.append(x)
    return forms

# Start from #44 POST!
_, t0_terms = quadratic(post, target, POST)
A_cur = mat_from_terms(t0_terms, n)
rk, ker = mat_rank_and_ker(A_cur, n)
print(f'Start #44 POST: rank={rk} ({rk//2} prods), ker_dim={len(ker)}', flush=True)

rng = random.Random(2026)
t0 = time.time()
visited_r8 = 0
best_prods = rk // 2

for step in range(400):
    # Pick random 8-dim subspace of ker (dim 14) -> dim=22 quotient!
    sub = []
    # random linear combos of ker (8 independent)
    while len(sub) < 8:
        c = rng.getrandbits(len(ker))
        if not c: continue
        v = 0
        for i in range(len(ker)):
            if c >> i & 1: v ^= ker[i]
        # check independence
        tmp = list(sub) + [v]
        piv = {}
        ok = True
        for r in tmp:
            x = r
            while x:
                bit = x.bit_length() - 1
                if bit in piv: x ^= piv[bit]
                else: piv[bit] = x; break
            else:
                ok = False; break
        if ok: sub.append(v)
    forms = quotient_basis(sub, n)
    assert len(forms) == 22
    proj = []
    for m in forms:
        a = 0; mm = m
        while mm:
            j = (mm & -mm).bit_length() - 1; a ^= b[j]; mm ^= 1 << j
        proj.append(a)
    cols = base + [u & w for u, w in combinations(proj, 2)]
    sol, nulls = solve_with_null(cols, y_m)
    assert sol is not None # Guaranteed since A_cur is in this space!!
    q0 = sol >> nb
    qnull = [nv >> nb for nv in nulls if (nv >> nb) != 0]
    k_n = min(len(qnull), 8)
    cur = q0
    neighbors_8 = []
    for st in range(1 << k_n):
        if st > 0:
            bit = (st & -st).bit_length() - 1
            cur ^= qnull[bit]
        r = rank2(cur, 22)
        if r < best_prods:
            best_prods = r
            print(f'>>> JACKPOT!! step={step} ({time.time()-t0:.1f}s): FOUND {r} PRODUCTS FOR POST!!', flush=True)
            print('  forms =', forms)
            # Reconstruct exact quadratic!
            break
        if r == 8:
            neighbors_8.append(cur)
    if best_prods < 8: break
    # Pick a random rank-8 neighbor (different from A_cur if available) to jump to!
    if neighbors_8:
        pick = rng.choice(neighbors_8)
        # Pull back `pick` (on 22 forms) to n x n matrix A_new!
        A_new = [0] * n
        for idx, (u, v) in enumerate(combinations(range(22), 2)):
            if pick >> idx & 1:
                fu, fv = forms[u], forms[v]
                # add fu^T fv + fv^T fu
                mm = fu
                while mm:
                    i = (mm & -mm).bit_length() - 1; mm ^= 1 << i
                    A_new[i] ^= fv & ~(1 << i)
                mm = fv
                while mm:
                    i = (mm & -mm).bit_length() - 1; mm ^= 1 << i
                    A_new[i] ^= fu & ~(1 << i)
        rk_n, ker_n = mat_rank_and_ker(A_new, n)
        if rk_n == 16 and A_new != A_cur:
            A_cur, ker = A_new, ker_n
            visited_r8 += 1
    if (step + 1) % 100 == 0:
        print(f'  step={step+1} ({time.time()-t0:.1f}s): jumps={visited_r8}, best={best_prods} prods', flush=True)

print(f'Walk done ({time.time()-t0:.1f}s): jumps={visited_r8}, best={best_prods} prods')
