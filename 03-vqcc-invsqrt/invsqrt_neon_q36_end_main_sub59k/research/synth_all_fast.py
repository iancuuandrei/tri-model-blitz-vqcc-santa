# SPDX-License-Identifier: Apache-2.0
"""Fast bounded-conflict SAT synthesis for ALL candidate MAIN & END optimizations."""
import time, random, numpy as np
from pathlib import Path
from pysat.solvers import Solver
from minand_struct import encode, extract, evaluate, blocks_allowed
import formulae

z = np.load(Path(__file__).resolve().parent / 'states_cache.npz')
v = z['v']
acc = {t: z[f'acc_{t}'] for t in range(11, 19)}
signs = {t: z[f'signs_{t}'] for t in range(11, 19)}
B = [(v >> i) & 1 for i in range(7)]  # B[0]=q15 .. B[6]=q21
w = {t + 9: 1 - signs[t] for t in range(11, 19)}

def sat_budget(name, cols, tgt, k, allowed=None, budget=150000, seed=1):
    pats = {}
    for i in range(len(tgt)):
        pats[tuple(int(c[i]) for c in cols)] = (int(tgt[i]),)
    n = len(cols)
    t0 = time.time()
    rnd = random.Random(seed)
    keys = list(pats)
    rnd.shuffle(keys)
    base, coef, row_clauses = encode(pats, n, 1, k, ret_rows=True, allowed=allowed)
    used = set()
    status = 'TIMEOUT'
    prog = None
    with Solver(name='cadical195', bootstrap_with=base) as s:
        for p in keys[:min(32, len(keys))]:
            s.append_formula(row_clauses(p, pats[p])); used.add(p)
        rem_budget = budget
        while rem_budget > 0:
            s.conf_budget(rem_budget)
            res = s.solve_limited()
            if res is None:
                status = 'TIMEOUT'
                break
            if not res:
                status = 'UNSAT'
                break
            mdl = set(l for l in s.get_model() if l > 0)
            cand = extract(mdl, coef, n, 1, k)
            bad = [p for p in keys if p not in used and evaluate(cand, n, p) != pats[p]]
            if not bad:
                status = 'SAT'
                prog = cand
                break
            for p in bad[:10]:
                s.append_formula(row_clauses(p, pats[p])); used.add(p)
            rem_budget = max(1, budget - s.accum_stats().get('conflicts', 0))
    dt = time.time() - t0
    print(f'{name:32s} n={n} keys={len(pats):3d} k={k}: {status:7s} ({dt:.2f}s)', flush=True)
    if prog:
        # verify on all keys
        for p, y in pats.items():
            assert evaluate(prog, n, p) == y
        internal = {j - n for g in prog['gates'] for j in g['left'] + g['right'] if j >= n}
        print(f'   internal={sorted(internal)} gates={prog["gates"]} out={prog["outputs"]}', flush=True)
    return status, prog

print('=== A. Endpoint digits/undigits ===')
# 1-temp 4-gate structures: {0:set(), 1:{0}, 2:set(), 3:{2}} or {0:set(), 1:{0}, 2:{0}, 3:{0}}
a1_pair = {0: set(), 1: {0}, 2: set(), 3: {2}}
a1_star = {0: set(), 1: {0}, 2: {0}, 3: {0}}
sat_budget('w23_1temp_pair_k4', [B[6],B[5],B[4],B[3],B[2],w[22]], w[23], 4, a1_pair)
sat_budget('w23_1temp_star_k4', [B[6],B[5],B[4],B[3],B[2],w[22]], w[23], 4, a1_star)
sat_budget('q19_1temp_pair_k4', [B[3],w[21],w[22],w[23],w[24],w[25]], B[4], 4, a1_pair)
sat_budget('q19_1temp_star_k4', [B[3],w[21],w[22],w[23],w[24],w[25]], B[4], 4, a1_star)
# Also check q19 with 2 temps (if w20 or w22 freed before q19!) or unrestricted k=4:
sat_budget('q19_unrest_k4', [B[3],w[21],w[22],w[23],w[24],w[25]], B[4], 4, None)
# q18 with 2 temps (blocks_allowed(6) -> 6 T vs #44 7 T!)
sat_budget('q18_2temp_k6', [B[2],w[20],w[21],w[22],w[23],w[24],w[25]], B[3], 6, blocks_allowed(6))
sat_budget('q18_2temp_k5', [B[2],w[20],w[21],w[22],w[23],w[24],w[25]], B[3], 5, blocks_allowed(5))
# q18_alt (when restored LAST after q19, q20, q21, with w24 measured -> 3 temps! inputs: q21,q20,q19,q17,w20,w21,w22,w23)
# Wait: does q18(q21,q20,q19,q17,w20,w21,w22,w23) even need w23? Let's test 7-8 inputs with 3-temp k=5,6!
a3_6 = {0:set(), 1:{0}, 2:{0,1}, 3:{0,1,2}, 4:{0,1,2}, 5:{0,1,2}}
a3_5 = {0:set(), 1:{0}, 2:{0,1}, 3:{0,1,2}, 4:{0,1,2}}
sat_budget('q18_last_3temp_k5', [B[6],B[5],B[4],B[2],w[20],w[21],w[22],w[23]], B[3], 5, a3_5)
sat_budget('q18_last_3temp_k4', [B[6],B[5],B[4],B[2],w[20],w[21],w[22],w[23]], B[3], 4, None)
# q19_first (if restored BEFORE q18, using q21,q20,q17,w20..w25? Wait check minimal inputs for q19 without q18!)

print('\n=== B. w22 (restore_top) and w21 (retire w21 for C=4!) ===')
sat_budget('w22_2temp_k6', [B[6],B[5],B[4],B[3],B[2],B[1],w[21]], w[22], 6, blocks_allowed(6))
sat_budget('w22_2temp_k5', [B[6],B[5],B[4],B[3],B[2],B[1],w[21]], w[22], 5, blocks_allowed(5))
# w22 with 3 temps (for width=23 frame_w22!)
sat_budget('w22_3temp_k5', [B[6],B[5],B[4],B[3],B[2],B[1],w[21]], w[22], 5, a3_5)
# w21 factored: g1(v) on 63 care keys, g0(v) on v0 keys
g0, g1 = {}, {}
for i in range(len(v)):
    vi = int(v[i]); a = int(w[20][i]); b = int(w[21][i])
    if a == 0: g0[vi] = b
    else: g1[vi] = b
both = np.array([vi for vi in range(128) if vi in g0 and vi in g1], np.int64)
by = np.array([g0[int(vi)] ^ g1[int(vi)] for vi in both], np.int64)
Bboth = [(both >> i) & 1 for i in range(7)]
for k in (4, 3):
    sat_budget(f'w21_g1_k{k}', Bboth, by, k, None)
v0 = np.array(sorted(g0.keys()), np.int64)
y0 = np.array([g0[int(vi)] for vi in v0], np.int64)
Bv0 = [(v0 >> i) & 1 for i in range(7)]
for k in (5, 4):
    sat_budget(f'w21_g0_k{k}', Bv0, y0, k, None)
# Direct w21(v[6..0], w20) with 3 temps! (at t=12, w22 is free -> 3 temps!)
a3_7 = {0:set(), 1:{0}, 2:{0,1}, 3:{0,1,2}, 4:{0,1,2}, 5:{0,1,2}, 6:{0,1,2}}
sat_budget('w21_3temp_k7', [B[6],B[5],B[4],B[3],B[2],B[1],B[0],w[20]], w[21], 7, a3_7, budget=250000)
sat_budget('w21_3temp_k6', [B[6],B[5],B[4],B[3],B[2],B[1],B[0],w[20]], w[21], 6, a3_6, budget=250000)

print('\n=== C. width=23 BM_HEAD frames (3 free wires!) ===')
for t, nv in [(16, 4), (15, 5), (14, 5), (13, 5)]:
    raw22 = (acc[t] >> 22) & 1
    prev_f = np.ones_like(v) if t == 16 else signs[t + 1]
    phys22 = raw22 ^ prev_f
    tgt = signs[t] ^ (0 if t == 16 else signs[t + 1])
    cols = [B[6 - i] for i in range(nv)] + [phys22]
    for k in (4, 3):
        st, _ = sat_budget(f'w23_frame{t}_k{k}', cols, tgt, k, None, budget=100000)
        if st != 'SAT': break

print('\n=== D. #44 BM_HEAD frames check (can any shrink?) ===')
for t, nm in [(16, 'frame16'), (15, 'frame15'), (14, 'frame14')]:
    raw23 = (acc[t] >> 23) & 1
    prev_f = np.ones_like(v) if t == 16 else signs[t + 1]
    phys23 = raw23 ^ prev_f
    tgt = signs[t] ^ (0 if t == 16 else signs[t + 1])
    cols = [B[6 - i] for i in range(4)] + [phys23]
    sat_budget(f'w24_{nm}_k2', cols, tgt, 2, None, budget=100000)
# Check #44 frame_w23 = w23(v[6..2], w22) at k=3:
sat_budget('w24_frame_w23_k3', [B[6],B[5],B[4],B[3],B[2],w[22]], w[23], 3, None, budget=100000)
