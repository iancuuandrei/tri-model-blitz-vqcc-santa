# SPDX-License-Identifier: Apache-2.0
"""Evaluate w21(v, w20) = g0(v) ^ (w20 & g1(v)) ANF, joint multi-output SAT, and 3-temp direct SAT!"""
import numpy as np, time, random
from pathlib import Path
from prefix import anf
from pysat.solvers import Solver
from minand_struct import encode, extract, evaluate

z = np.load(Path(__file__).resolve().parent / 'states_cache.npz')
v = z['v']
signs = {t: z[f'signs_{t}'] for t in range(11, 19)}
B = [(v >> i) & 1 for i in range(7)]
w20 = 1 - signs[11]
w21 = 1 - signs[12]

g0, g1 = {}, {}
for i in range(len(v)):
    vi = int(v[i]); a = int(w20[i]); b = int(w21[i])
    if a == 0: g0[vi] = b
    else: g1[vi] = b

only0 = [vi for vi in range(128) if vi in g0 and vi not in g1]
only1 = [vi for vi in range(128) if vi in g1 and vi not in g0]
both = [vi for vi in range(128) if vi in g0 and vi in g1]
diff = [vi for vi in both if g0[vi] != g1[vi]]
print(f'only0={len(only0)}, only1={len(only1)}, both={len(both)}, diff(g1=1)={len(diff)}, same(g1=0)={len(both)-len(diff)}')

# Wait: for vi in only0: w21(vi, 0) = g0[vi], and g1[vi] is DON'T CARE!
# For vi in only1: w21(vi, 1) = g0[vi] ^ g1[vi] = g1_val[vi] -> SO g0[vi] = g1_val[vi] ^ g1[vi] (coupled)!
# That means: FIRST find the CHEAPEST g1(v) on `both` (63 care keys!), evaluate g1(v) on all 128 v's,
# THEN g0(v) is fully determined on all 128 v's (g0[vi] = g1_val[vi] ^ g1(vi) on only1)!
# Let's check g1(v) SAT for k=5, 4, 3 and g0(v) SAT for k=6, 5!

def sat_fn(name, pats, n, m, k, allowed=None, budget=80000, seed=1):
    t0 = time.time()
    keys = list(pats); random.Random(seed).shuffle(keys)
    base, coef, rc = encode(pats, n, m, k, ret_rows=True, allowed=allowed)
    used = set(); prog = None; st = 'TIMEOUT'
    with Solver(name='cadical195', bootstrap_with=base) as s:
        for p in keys[:min(40, len(keys))]: s.append_formula(rc(p, pats[p])); used.add(p)
        rem = budget
        while rem > 0:
            s.conf_budget(rem); r = s.solve_limited()
            if r is None: st = 'TIMEOUT'; break
            if not r: st = 'UNSAT'; break
            cand = extract({l for l in s.get_model() if l > 0}, coef, n, m, k)
            bad = [p for p in keys if p not in used and evaluate(cand, n, p) != pats[p]]
            if not bad: st = 'SAT'; prog = cand; break
            for p in bad[:15]: s.append_formula(rc(p, pats[p])); used.add(p)
            rem = max(1, budget - s.accum_stats().get('conflicts', 0))
    print(f'  {name:26s} n={n} m={m} keys={len(pats):3d} k={k}: {st:7s} ({time.time()-t0:.2f}s)', flush=True)
    return st, prog

pats_g1 = {tuple((vi >> j) & 1 for j in range(7)): (g0[vi] ^ g1[vi],) for vi in both}
g1_prog = None
for k in (5, 4):
    st, p = sat_fn(f'g1_k{k}', pats_g1, 7, 1, k, budget=100000)
    if st == 'SAT': g1_prog = p
    else: break

# Also test direct w21(v[6..0], w20) at k=8, 7 with 3-temp allowed!
pats_w21 = {}
for i in range(len(v)):
    key = tuple(int(B[j][i]) for j in range(7)) + (int(w20[i]),)
    pats_w21[key] = (int(w21[i]),)
# 3-temp allowed for k=8: 2 blocks of 4? Wait: with 3 temps, ANY k gates with <= 3 internal gates is k T!
# Or block [0,1,2,3] (3 internal + 1 out) + block [4,5,6,7] (3 internal + 1 out) = 8 T with 3 temps!!
a3_8_blk = {0:set(), 1:{0}, 2:{0,1}, 3:{0,1,2}, 4:set(), 5:{4}, 6:{4,5}, 7:{4,5,6}}
a3_8_star = {0:set(), 1:{0}, 2:{0,1}, 3:{0,1,2}, 4:{0,1,2}, 5:{0,1,2}, 6:{0,1,2}, 7:{0,1,2}}
sat_fn('w21_3temp_blk_k8', pats_w21, 8, 1, 8, allowed=a3_8_blk, budget=120000)
sat_fn('w21_3temp_star_k8', pats_w21, 8, 1, 8, allowed=a3_8_star, budget=120000)
sat_fn('w21_unrest_k7', pats_w21, 8, 1, 7, allowed=None, budget=120000)
if g1_prog:
    # Build full g0 consistent with g1_prog!
    pats_g0 = {}
    for vi in range(128):
        pt = tuple((vi >> j) & 1 for j in range(7))
        g1v = evaluate(g1_prog, 7, pt)[0]
        if vi in g0: pats_g0[pt] = (g0[vi],)
        elif vi in g1: pats_g0[pt] = (g1[vi] ^ g1v,)
    for k in (6, 5):
        st, _ = sat_fn(f'g0_given_g1_k{k}', pats_g0, 7, 1, k, budget=100000)
        if st != 'SAT': break
