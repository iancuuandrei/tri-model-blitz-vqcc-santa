# SPDX-License-Identifier: Apache-2.0
"""Test relaxed-symmetry SAT for 6.50 T q18 (restore_top structure, saves -0.50 T!)."""
import time, random, numpy as np
from pathlib import Path
from pysat.formula import IDPool
from pysat.solvers import Solver
from minand_struct import extract, evaluate

z = np.load(Path(__file__).resolve().parent / 'states_cache.npz')
v = z['v']
signs = {t: z[f'signs_{t}'] for t in range(11, 19)}
B = [(v >> i) & 1 for i in range(7)]
w = {t + 9: 1 - signs[t] for t in range(11, 19)}

def encode_restore_top(pats, n, k=6):
    pool = IDPool(); cls = []
    T = pool.id('T'); cls.append([T]); F = -T
    def xor2(a, b):
        c = pool.id()
        cls.extend([[-a,-b,-c],[a,b,-c],[a,-b,c],[-a,b,c]])
        return c
    def and2(a, b):
        c = pool.id()
        cls.extend([[-c,a],[-c,b],[c,-a,-b]])
        return c
    def xor_list(lits):
        if not lits: return F
        acc = lits[0]
        for x in lits[1:]: acc = xor2(acc, x)
        return acc
    coef = {}
    for t in range(k):
        for side in 'LR':
            for j in range(n + t):
                coef[(t, side, j)] = pool.id(('c', t, side, j))
    for j in range(1 + n + k):
        coef[('o', 0, j)] = pool.id(('o', 0, j))
    # Structure: gates 3,4,5 only read {0,1,2} (never 3,4,5); gate 2 reads b=m0^m1; gates 3,4,5 read a=m0^m2, b=m0^m1!
    for t in (3, 4, 5):
        for s in range(3, t):
            for side in 'LR':
                cls.append([-coef[(t, side, n + s)]])
    for side in 'LR':
        c0, c1 = coef[(2, side, n + 0)], coef[(2, side, n + 1)]
        cls.extend([[-c0, c1], [c0, -c1]])
    for t in (3, 4, 5):
        for side in 'LR':
            c0, c1, c2 = coef[(t, side, n + 0)], coef[(t, side, n + 1)], coef[(t, side, n + 2)]
            cls.extend([[-c0,-c1,-c2],[-c0,c1,c2],[c0,-c1,c2],[c0,c1,-c2]])
    # Only enforce non-zero L and R (no heavy echelon constraints fighting parity!)
    for t in range(k):
        for side in 'LR':
            cls.append([coef[(t, side, j)] for j in range(n + t)])
    def row_clauses(p, ys):
        start = len(cls); g = []
        for t in range(k):
            vals = []
            for side in 'LR':
                terms = [coef[(t, side, i)] for i in range(n) if p[i]]
                terms += [and2(coef[(t, side, n + s)], g[s]) for s in range(t)]
                vals.append(xor_list(terms))
            g.append(and2(vals[0], vals[1]))
        terms = [coef[('o', 0, 0)]] + [coef[('o', 0, 1 + i)] for i in range(n) if p[i]]
        terms += [and2(coef[('o', 0, 1 + n + s)], g[s]) for s in range(k)]
        v_lit = xor_list(terms)
        cls.append([v_lit] if ys[0] else [-v_lit])
        out = cls[start:]; del cls[start:]
        return out
    return cls, coef, row_clauses

def run_sat(name, cols, tgt, budget=500000, seed=1):
    pats = {tuple(int(c[i]) for c in cols): (int(tgt[i]),) for i in range(len(tgt))}
    n = len(cols); t0 = time.time()
    keys = list(pats); random.Random(seed).shuffle(keys)
    base, coef, rc = encode_restore_top(pats, n, 6)
    used = set(); prog = None; st = 'TIMEOUT'
    with Solver(name='cadical195', bootstrap_with=base) as s:
        for p in keys[:40]: s.append_formula(rc(p, pats[p])); used.add(p)
        rem = budget
        while rem > 0:
            s.conf_budget(rem); r = s.solve_limited()
            if r is None: st = 'TIMEOUT'; break
            if not r: st = 'UNSAT'; break
            cand = extract({l for l in s.get_model() if l > 0}, coef, n, 1, 6)
            bad = [p for p in keys if p not in used and evaluate(cand, n, p) != pats[p]]
            if not bad: st = 'SAT'; prog = cand; break
            for p in bad[:15]: s.append_formula(rc(p, pats[p])); used.add(p)
            rem = max(1, budget - s.accum_stats().get('conflicts', 0))
    print(f'{name:24s}: {st:7s} ({time.time()-t0:.2f}s)', flush=True)
    if prog:
        print('  GATES =', prog['gates'], flush=True)
        print('  OUT   =', prog['outputs'], flush=True)
    return st, prog

run_sat('w22_relaxed_sanity', [B[6],B[5],B[4],B[3],B[2],B[1],w[21]], w[22], budget=150000, seed=1)
run_sat('q18_relaxed_s1', [B[2],w[20],w[21],w[22],w[23],w[24],w[25]], B[3], budget=300000, seed=1)
run_sat('q18_relaxed_s2', [B[2],w[20],w[21],w[22],w[23],w[24],w[25]], B[3], budget=300000, seed=7)
