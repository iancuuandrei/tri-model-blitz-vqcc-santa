# SPDX-License-Identifier: Apache-2.0
"""1. Check affine codim of k>=8 in PRE/POST.
2. Search for rank<=7 single quadratic POST & PRE, AND Q1(2)&Q2(3) for PRE!
3. Check generalized clifford.py window/commutation on #44 invsqrt.kmx!
"""
import numpy as np, random, time
from pathlib import Path
from newproj import signals
from scale import projection
from class_opt import one_product
from prefix import solve
from rare import factors

k, pre, post = signals()
aux = one_product([w[:63] for w in pre], np.arange(1, 64) > 3)
fi = one_product([w[:63] for w in pre], (k[:63] != 9).astype(int))
pre_plus2 = pre + [projection(pre, aux), projection(pre, fi)]
target = (k >= 8).astype(int)

def pack(a):
    return int.from_bytes(np.packbits(np.asarray(a, dtype=np.uint8), bitorder='little'), 'little')

# 1. Check affine codimension of the 63 ones (k>=8) in PRE and POST!
for nm, bits in [('PRE', pre), ('PRE+2', pre_plus2), ('POST', post)]:
    M = np.column_stack([np.ones(63, dtype=np.uint8)] + [b[:63].astype(np.uint8) for b in bits])
    # Gaussian elimination over GF(2) on columns
    rows = [int.from_bytes(np.packbits(M[:, j], bitorder='little'), 'little') for j in range(M.shape[1])]
    pivs = {}
    nulls = 0
    for r in rows:
        x = r
        while x:
            p = x.bit_length() - 1
            if p in pivs: x ^= pivs[p]
            else: pivs[p] = x; break
        else:
            nulls += 1
    print(f'{nm:6s}: n={len(bits)}, affine rank on 63 ones = {len(pivs)}/{len(bits)+1}, linear identities = {nulls}')

# 2. Search PRE_plus2 for Q1(2) & Q2(3) (= 5 prods + 1 AND = 6 T, saving -2 T in FOLD_K rev!)
# Wait: earlier Q1(2) got rem=58 zeros; let's check if Q1(2) with rem<=62 allows Q2(3) (which has 1+28+3*28=113 cols >= 63+50!)
def find_conj(name, bits, y, r1=2, r2=3, n_q1=10000, n_q2=4000):
    b = [pack(c) for c in bits]
    n = len(b); y_m = pack(y); one = (1 << len(y)) - 1; zeros = one ^ y_m
    ones_idx = [i for i in range(len(y)) if y[i]]
    zeros_idx = [i for i in range(len(y)) if not y[i]]
    rng = random.Random(777)
    top = []
    for t in range(n_q1):
        Ls = []; Ldesc = []
        for _ in range(r1):
            m = rng.getrandbits(n); p = rng.getrandbits(1)
            v = one if p else 0
            for i in range(n):
                if m >> i & 1: v ^= b[i]
            Ls.append(v); Ldesc.append((m, p))
        cols = [one] + b + [L & c for L in Ls for c in b]
        nz = min(len(zeros_idx), len(cols) - 63 - 2)
        sel = rng.sample(zeros_idx, nz)
        msel = sum(1 << i for i in ones_idx + sel)
        sol = solve([c & msel for c in cols], y_m)
        if sol is None: continue
        q1 = 0
        for j, c in enumerate(cols):
            if sol >> j & 1: q1 ^= c
        rem = (q1 & zeros).bit_count()
        if len(top) < 8 or rem < top[-1][0]:
            top.append((rem, Ldesc, sol, q1))
            top.sort(key=lambda x: x[0])
            top = top[:8]
    print(f'{name} top Q1({r1}) rem zeros: {[x[0] for x in top]}', flush=True)
    for rem, Ldesc, sol1, q1 in top:
        # Check if Q2(r2) solves on q1!
        for t in range(n_q2):
            Ls2 = []; L2desc = []
            for _ in range(r2):
                m = rng.getrandbits(n); p = rng.getrandbits(1)
                v = one if p else 0
                for i in range(n):
                    if m >> i & 1: v ^= b[i]
                Ls2.append(v); L2desc.append((m, p))
            cols2 = [one & q1] + [c & q1 for c in b] + [(L & c) & q1 for L in Ls2 for c in b]
            sol2 = solve(cols2, y_m)
            if sol2 is not None:
                print(f'  >>> {name} FOUND Q1({r1}) & Q2({r2}) (rem={rem}, trial={t})! Total prods={r1+r2} (+1 AND = {r1+r2+1} T)!', flush=True)
                return (Ldesc, sol1), (L2desc, sol2)
    print(f'  {name} Q1({r1}) & Q2({r2}) not found in {n_q2} trials', flush=True)
    return None

find_conj('PRE_plus2', pre_plus2, target, r1=2, r2=3, n_q1=8000, n_q2=4000)

# 3. Search single-quadratic rank <= 7 for POST (n=30)!
# Notice: a rank-r quadratic has form const ^ lin ^ sum_{a=1}^r L_a & R_a!
# If we fix r=7 random linear forms L_1..L_7, there are 1 + 30 + 7*30 = 241 < 255 linear unknowns!
# Wait: 7*30 = 210 + 31 = 241, ONLY 14 short of 255!
# What about alternating minimization OR subspace projection of dim 20..23?
# Wait: dim 22 has C(22,2)=231 + 31 = 262 >= 255, and an alternating 22x22 matrix has max rank 22 -> 11 products!
# In #44, random 22-dim projections got rank 16 (8 products) out of 22!
# What is the distribution of ranks for dim 21 (C(21,2)=210 + 31 = 241 < 255 -> rare!), dim 22 (262 >= 255)?
def search_single_quad(name, bits, y, dim=22, trials=400):
    b = [pack(c) for c in bits]
    n = len(b); y_m = pack(y); one = (1 << len(y)) - 1
    rng = random.Random(42)
    best = 99
    from itertools import combinations
    for t in range(trials):
        proj = [rng.getrandbits(n) for _ in range(dim)]
        vs = []
        for m in proj:
            v = 0
            for i in range(n):
                if m >> i & 1: v ^= b[i]
            vs.append(v)
        cols = [one] + b + [u & w for u, w in combinations(vs, 2)]
        sol = solve(cols, y_m)
        if sol is None: continue
        # Compute symplectic rank of the dim x dim alternating matrix directly! (FAST!)
        # Wait: pull back to dim x dim first — rank of pullback <= rank of dim x dim matrix!
        idx = 1 + n
        adj = [0] * dim
        for i in range(dim):
            for j in range(i + 1, dim):
                if sol >> idx & 1:
                    adj[i] ^= 1 << j
                    adj[j] ^= 1 << i
                idx += 1
        # Rank of skew-symmetric matrix over GF(2) = 2 * (#products)!
        piv = {}
        for r in adj:
            x = r
            while x:
                p = x.bit_length() - 1
                if p in piv: x ^= piv[p]
                else: piv[p] = x; break
        prods = len(piv) // 2
        if prods < best:
            best = prods
            print(f'  {name} dim={dim} trial={t}: new best rank/2 = {prods} products!', flush=True)
    print(f'{name} dim={dim} best over {trials} trials = {best} products')

search_single_quad('POST', post, target, dim=22, trials=300)

# 4. Check wider clifford.py scan on #44 invsqrt.kmx (commuting past Z/CZ/Z_POW, wider window, more CCXs)!
from clifford import window, operands, bits as get_bits, CONST
kmx_path = Path(__file__).resolve().parent.parent / 'src' / 'baseline_44' / 'invsqrt.kmx'
lines = kmx_path.read_text().splitlines()
# Test: in #44 invsqrt.kmx, if we strip Z/CZ/Z_POW/NEG? Wait: Z_POW commutes with CCX ONLY if Z_POW's qubit is not CCX's target!
# Let's check how many extra CCX reductions exist in windows up to 400 lines with up to 12 CCXs!
extra = 0
k = 0
while k < len(lines):
    s = lines[k]
    if s.startswith('CCX ') and ' if ' not in s:
        ends = []
        for j in range(k + 1, min(k + 401, len(lines))):
            y = lines[j]
            if not y.startswith(('CX ', 'X ', 'CCX ')) or ' if ' in y: break
            if y.startswith('CCX '):
                ends.append(j + 1)
                if len(ends) >= 12: break
        for j in reversed(ends):
            r = window(lines[k:j])
            if r:
                extra += r[1]
                k = j; break
        else:
            k += 1
    else:
        k += 1
print(f'Wider clifford.py (400 lines, 12 CCXs) on #44 invsqrt.kmx: extra products saved = {extra}')
