# SPDX-License-Identifier: Apache-2.0
"""Check last two major gems before production coding:
1. q18 with exact restore_top constraint (6.50 T vs 7.00 T -> -0.50 T!)
2. w21 on v[6]=1 (95 keys) and v[6]=0 (96 keys) + unrestricted k=8/9 -> check if restore_w21 <= 10.5 T!
3. Extract clean deterministic seed for PRE_plus2 = Q1(2) & Q2(3) (-2.00 T in FOLD_K rev!)
"""
import time, random, numpy as np
from pathlib import Path
from pysat.solvers import Solver
from minand_struct import encode, extract, evaluate
from prefix import anf

z = np.load(Path(__file__).resolve().parent / 'states_cache.npz')
v = z['v']
signs = {t: z[f'signs_{t}'] for t in range(11, 19)}
B = [(v >> i) & 1 for i in range(7)]  # B[0]=q15 .. B[6]=q21
w = {t + 9: 1 - signs[t] for t in range(11, 19)}

# 1. Exact restore_top SAT constraint for q18 (k=6, 2 temps -> 6.50 T!):
# In restore_top:
#   a = m0 (gate 0)
#   b = m0 ^ m1 (gate 1 reads gate 0; then b ^= a)
#   a = m0 ^ m2 (gate 2 reads ONLY b = m0^m1, NOT m0 and m1 separately! -> coef(2, side, n+0) == coef(2, side, n+1))
#   gates 3, 4, 5 read ONLY a = m0^m2 and b = m0^m1 -> coef(t, side, n+0) == coef(t, side, n+1) ^ coef(t, side, n+2)
#   output reads ONLY b (before overwrite) or a, b (linear terms in a=m0^m2 and b=m0^m1 + m1 before overwrite -> ANY linear combo of m0, m1, m2 is OK because we can XOR b into t BEFORE overwriting a, and XOR a into t BEFORE overwriting a!! Wait: YES! At the moment m0 is in a, we can cx(a, t); when m1 is in b, cx(b, t); when m0^m2 is in a, cx(a, t)! So ANY output linear combo of m0, m1, m2 works at 0 T!)
def sat_restore_top(name, cols, tgt, k=6, budget=250000, seed=1):
    pats = {}
    for i in range(len(tgt)):
        pats[tuple(int(c[i]) for c in cols)] = (int(tgt[i]),)
    n = len(cols); t0 = time.time()
    keys = list(pats); random.Random(seed).shuffle(keys)
    # Gate 2 only reads {0, 1}; gates 3..5 only read {0, 1, 2} (no gate >=3 is internal!)
    allowed = {0: set(), 1: {0}, 2: {0, 1}, 3: {0, 1, 2}, 4: {0, 1, 2}, 5: {0, 1, 2}}
    base, coef, rc = encode(pats, n, 1, k, ret_rows=True, allowed=allowed)
    # Add exact restore_top parity clauses!
    # Gate 2: coef(2, side, n+0) <-> coef(2, side, n+1)
    for side in 'LR':
        c0 = coef[(2, side, n + 0)]
        c1 = coef[(2, side, n + 1)]
        base.extend([[-c0, c1], [c0, -c1]])
    # Gates 3, 4, 5: coef(t, side, n+0) == coef(t, side, n+1) ^ coef(t, side, n+2)
    for t in (3, 4, 5):
        for side in 'LR':
            c0 = coef[(t, side, n + 0)]
            c1 = coef[(t, side, n + 1)]
            c2 = coef[(t, side, n + 2)]
            # c0 ^ c1 ^ c2 == 0 -> even parity:
            base.extend([[-c0, -c1, -c2], [-c0, c1, c2], [c0, -c1, c2], [c0, c1, -c2]])
    used = set(); prog = None; st = 'TIMEOUT'
    with Solver(name='cadical195', bootstrap_with=base) as s:
        for p in keys[:min(36, len(keys))]: s.append_formula(rc(p, pats[p])); used.add(p)
        rem = budget
        while rem > 0:
            s.conf_budget(rem); r = s.solve_limited()
            if r is None: st = 'TIMEOUT'; break
            if not r: st = 'UNSAT'; break
            cand = extract({l for l in s.get_model() if l > 0}, coef, n, 1, k)
            bad = [p for p in keys if p not in used and evaluate(cand, n, p) != pats[p]]
            if not bad: st = 'SAT'; prog = cand; break
            for p in bad[:12]: s.append_formula(rc(p, pats[p])); used.add(p)
            rem = max(1, budget - s.accum_stats().get('conflicts', 0))
    print(f'{name:28s} n={n} keys={len(pats):3d} k={k}: {st:7s} ({time.time()-t0:.2f}s)', flush=True)
    if prog:
        print('  GATES =', prog['gates'], flush=True)
        print('  OUT   =', prog['outputs'], flush=True)
    return st, prog

print('=== 1. Test restore_top SAT on w22 (sanity check!) and q18 (-0.50 T!) ===')
sat_restore_top('w22_sanity_6.5T', [B[6],B[5],B[4],B[3],B[2],B[1],w[21]], w[22], 6, budget=120000, seed=1)
for sd in (1, 2, 3):
    st, p = sat_restore_top(f'q18_6.5T_seed{sd}', [B[2],w[20],w[21],w[22],w[23],w[24],w[25]], B[3], 6, budget=200000, seed=sd)
    if st == 'SAT': break

print('\n=== 2. Check w21 split by v[6] (high half vs low half) ===')
def sat_gen(name, cols, tgt, k, budget=120000, seed=1):
    pats = {}
    for i in range(len(tgt)):
        pats[tuple(int(c[i]) for c in cols)] = (int(tgt[i]),)
    n = len(cols); t0 = time.time()
    keys = list(pats); random.Random(seed).shuffle(keys)
    base, coef, rc = encode(pats, n, 1, k, ret_rows=True)
    used = set(); prog = None; st = 'TIMEOUT'
    with Solver(name='cadical195', bootstrap_with=base) as s:
        for p in keys[:min(36, len(keys))]: s.append_formula(rc(p, pats[p])); used.add(p)
        rem = budget
        while rem > 0:
            s.conf_budget(rem); r = s.solve_limited()
            if r is None: st = 'TIMEOUT'; break
            if not r: st = 'UNSAT'; break
            cand = extract({l for l in s.get_model() if l > 0}, coef, n, 1, k)
            bad = [p for p in keys if p not in used and evaluate(cand, n, p) != pats[p]]
            if not bad: st = 'SAT'; prog = cand; break
            for p in bad[:12]: s.append_formula(rc(p, pats[p])); used.add(p)
            rem = max(1, budget - s.accum_stats().get('conflicts', 0))
    print(f'{name:28s} n={n} keys={len(pats):3d} k={k}: {st:7s} ({time.time()-t0:.2f}s)', flush=True)
    return st, prog

hi = (B[6] == 1)
lo = (B[6] == 0)
cols_hi = [B[5][hi], B[4][hi], B[3][hi], B[2][hi], B[1][hi], B[0][hi], w[20][hi]]
cols_lo = [B[5][lo], B[4][lo], B[3][lo], B[2][lo], B[1][lo], B[0][lo], w[20][lo]]
for k in (5, 6):
    st, _ = sat_gen(f'w21_v6eq1_k{k}', cols_hi, w[21][hi], k, budget=100000)
    if st == 'SAT': break
for k in (6, 7):
    st, _ = sat_gen(f'w21_v6eq0_k{k}', cols_lo, w[21][lo], k, budget=100000)
    if st == 'SAT': break
