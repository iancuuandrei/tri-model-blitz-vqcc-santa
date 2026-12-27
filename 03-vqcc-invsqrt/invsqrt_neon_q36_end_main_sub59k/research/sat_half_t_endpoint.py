# SPDX-License-Identifier: Apache-2.0
"""Fast SAT for 4.50 T w23, 4.50 T q19, and 6.50 T q18 using conditional HMR replay!"""
import time, random, numpy as np
from pathlib import Path
from pysat.solvers import Solver
from minand_struct import encode, extract, evaluate

z = np.load(Path(__file__).resolve().parent / 'states_cache.npz')
v = z['v']
signs = {t: z[f'signs_{t}'] for t in range(11, 19)}
B = [(v >> i) & 1 for i in range(7)]  # B[0]=q15 .. B[6]=q21
w = {t + 9: 1 - signs[t] for t in range(11, 19)}

def sat(name, cols, tgt, k, allowed=None, budget=250000, seed=1):
    pats = {}
    for i in range(len(tgt)):
        pats[tuple(int(c[i]) for c in cols)] = (int(tgt[i]),)
    n = len(cols); t0 = time.time()
    keys = list(pats); random.Random(seed).shuffle(keys)
    base, coef, rc = encode(pats, n, 1, k, ret_rows=True, allowed=allowed)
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
        print('  OUT =', prog['outputs'], 'GATES =', prog['gates'], flush=True)
    return st, prog

# 1-temp 4.50 T constraint: g0 -> t, g1(g0) -> h, HMR(t), g2(g1) -> t, g3(g1) -> t, HMR(h) + 0.5*repay(g0)!
# Notice g0 must NOT appear in outputs[0] either? Wait: if g0 is in outputs[0], we can't add it after HMR(t)!
# Actually: if g0 IS in outputs[0], g1 can be g1 ^ g0? Wait: check if output uses g0 after solving!
a_45 = {0: set(), 1: {0}, 2: {1}, 3: {1}}
# Also check 1-temp 4.50 T where g0 -> h, g1 -> t, HMR(h)? No, same up to relabeling.
sat('w23_4.5T', [B[6],B[5],B[4],B[3],B[2],w[22]], w[23], 4, a_45, budget=150000)
sat('q19_4.5T', [B[3],w[21],w[22],w[23],w[24],w[25]], B[4], 4, a_45, budget=150000)

# 2-temp 6.50 T constraint for q18:
# g0 -> a, g1(g0) -> b, HMR(a), g2(g1) -> a, g3..5(g1, g2) -> target, HMR(a), HMR(b) + 0.5*repay(g0)!
a_65 = {0: set(), 1: {0}, 2: {1}, 3: {1, 2}, 4: {1, 2}, 5: {1, 2}}
sat('q18_6.5T', [B[2],w[20],w[21],w[22],w[23],w[24],w[25]], B[3], 6, a_65, budget=250000)
# Also test q18 with g0 -> a, g1 -> b, g2(g0, g1) -> target? No, if g0, g1 are independent, g2(g0,g1) -> a? Wait:
# restore_top style for q18: g0 -> a, g1(g0) -> b, b ^= a (so b = g0^g1), g2(b) -> a (so a = g0^g2),
# then g3..5 read (a, b) -> target, HMR(a), HMR(b) + 0.5*repay(g0)!
# Wait: in SAT, if g2 only reads {1} (which we can interpret as b = g0^g1 after linear change!),
# a_65 ALREADY ALLOWS g3..5 to read {1, 2} = {b, a}!
# What about g2 reading {0, 1} ONLY if g0 is erased? No, a_65 is exact!
# Also test q18 unrestricted k=6 with a SECOND seed just in case we get one with <=2 internal or restore_top form!
# Wait: what about q18 with 2 independent blocks [g0, g1 -> a, b] + g2..5 reading {0, 1} = 6.00 T (ONLY 2 INTERNAL GATES!!)?!
a_60_2int = {0: set(), 1: {0}, 2: {0, 1}, 3: {0, 1}, 4: {0, 1}, 5: {0, 1}}
sat('q18_6.0T_2int', [B[2],w[20],w[21],w[22],w[23],w[24],w[25]], B[3], 6, a_60_2int, budget=200000)
sat('w22_6.0T_2int', [B[6],B[5],B[4],B[3],B[2],B[1],w[21]], w[22], 6, a_60_2int, budget=200000)
