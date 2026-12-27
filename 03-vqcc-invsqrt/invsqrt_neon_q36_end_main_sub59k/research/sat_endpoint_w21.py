# SPDX-License-Identifier: Apache-2.0
"""Targeted SAT synthesis for w22_2temp_k6 (-0.5 T), q18_2temp_k6 (-1.0 T), and restore orders + w21!"""
import time, random, numpy as np
from pathlib import Path
from pysat.solvers import Solver
from minand_struct import encode, extract, evaluate, blocks_allowed

z = np.load(Path(__file__).resolve().parent / 'states_cache.npz')
v = z['v']
signs = {t: z[f'signs_{t}'] for t in range(11, 19)}
B = [(v >> i) & 1 for i in range(7)]  # B[0]=q15 .. B[6]=q21
w = {t + 9: 1 - signs[t] for t in range(11, 19)}

# 1. Check ALL 6 restore orders of (q18, q19, q20) to see if q18 can EVER be restored with 3 free wires!
print('=== 1. Check minimal inputs for q19 without q18, and q20 without q18 ===')
def det(name, cols, tgt):
    pats = {}; bad = 0
    for i in range(len(tgt)):
        k = tuple(int(c[i]) for c in cols)
        val = int(tgt[i])
        if k in pats and pats[k] != val: bad += 1
        pats[k] = val
    print(f'  {name:42s}: keys={len(pats):3d}, collisions={bad}')
    return bad == 0

det('q19(q21, q17, w20..w25)', [B[6],B[2],w[20],w[21],w[22],w[23],w[24],w[25]], B[4])
det('q20(q21, q17, w20..w25)', [B[6],B[2],w[20],w[21],w[22],w[23],w[24],w[25]], B[5])
det('q20(q21, w21..w25)',      [B[6],w[21],w[22],w[23],w[24],w[25]], B[5])
det('q20(q21, w22..w25)',      [B[6],w[22],w[23],w[24],w[25]], B[5])
det('q19(q21, q20, w21..w25)', [B[6],B[5],w[21],w[22],w[23],w[24],w[25]], B[4])
det('q19(q21, q20, w22..w25)', [B[6],B[5],w[22],w[23],w[24],w[25]], B[4])
det('q18(q21, q20, q19, q17, w20..w23)', [B[6],B[5],B[4],B[2],w[20],w[21],w[22],w[23]], B[3])
det('q18(q20, q19, q17, w20..w23)',      [B[5],B[4],B[2],w[20],w[21],w[22],w[23]], B[3])
det('q18(q19, q17, w20..w23)',           [B[4],B[2],w[20],w[21],w[22],w[23]], B[3])
det('q18(q19, q17, w20..w22)',           [B[4],B[2],w[20],w[21],w[22]], B[3])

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
    print(f'  {name:34s} n={n} keys={len(pats):3d} k={k}: {st:7s} ({time.time()-t0:.2f}s)', flush=True)
    if prog:
        print('    prog =', prog, flush=True)
    return st, prog

print('\n=== 2. Check q20 -> q19 -> q18 REVERSE restore order (w24 freed BEFORE q18 -> 3 temps? Wait!) ===')
# Wait: at start of restore(): 3 free wires!
# Order A (q20 FIRST -> q19 SECOND -> q18 THIRD!):
# - Reclaim q20 (2 free wires left!): compute q20(q21, w21..w25) -> check gate count!
# - Reclaim q19 (1 free wire left!): compute q19(q21, q20, w21..w25) -> check gate count!
#   Wait: AFTER q20 and q19 are restored, w25 is uncomputed (`M[0] ^= M[1]&w24`), THEN w24 is MEASURED (`HMR`, +1 free wire -> 2 free wires!)!
#   Wait: AND w23 is MEASURED (`HMR`, +1 free wire -> 3 free wires!!) IF q18 does NOT need w23!!
#   OH!! MY!! GOD!! CHECK `q18(q19, q17, w20..w22)` ABOVE!! IF THAT HAS 0 COLLISIONS, THEN w25, w24, AND w23 CAN ALL BE MEASURED BEFORE q18!!
if det('CHECK q18(q21,q20,q19,q17,w20..w22)', [B[6],B[5],B[4],B[2],w[20],w[21],w[22]], B[3]):
    sat('q18_no_w23_k5', [B[6],B[5],B[4],B[2],w[20],w[21],w[22]], B[3], 5, budget=200000)
    sat('q18_no_w23_k4', [B[6],B[5],B[4],B[2],w[20],w[21],w[22]], B[3], 4, budget=200000)

# Test q20(q21, w22..w25) and q19(q21, q20, w21..w25):
if det('CHECK q20(q21, w22..w25)', [B[6],w[22],w[23],w[24],w[25]], B[5]):
    for k in (2, 3):
        st, _ = sat(f'q20_first_k{k}', [B[6],w[22],w[23],w[24],w[25]], B[5], k, budget=100000)
        if st == 'SAT': break
if det('CHECK q19(q21, q20, w21..w25)', [B[6],B[5],w[21],w[22],w[23],w[24],w[25]], B[4]):
    # Check minimal inputs for q19 with q20!
    for nm, cols in [
        ('q19(q20, w21..w25)', [B[5],w[21],w[22],w[23],w[24],w[25]]),
        ('q19(q20, w21..w24)', [B[5],w[21],w[22],w[23],w[24]]),
        ('q19(q21, q20, w21..w24)', [B[6],B[5],w[21],w[22],w[23],w[24]]),
        ('q19(q21, q20, w21..w23)', [B[6],B[5],w[21],w[22],w[23]]),
    ]:
        if det('  sub ' + nm, cols, B[4]):
            for k in (3, 4):
                st, _ = sat(f'{nm}_k{k}', cols, B[4], k, budget=120000)
                if st == 'SAT': break

print('\n=== 3. Deeper budget SAT for w22_2temp_k6 (-0.5 T) and q18_2temp_k6 (-1.0 T) ===')
sat('w22_2temp_k6', [B[6],B[5],B[4],B[3],B[2],B[1],w[21]], w[22], 6, blocks_allowed(6), budget=250000)
sat('q18_2temp_k6', [B[2],w[20],w[21],w[22],w[23],w[24],w[25]], B[3], 6, blocks_allowed(6), budget=250000)
