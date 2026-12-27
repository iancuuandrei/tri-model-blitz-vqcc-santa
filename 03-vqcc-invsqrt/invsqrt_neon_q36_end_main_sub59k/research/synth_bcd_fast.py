# SPDX-License-Identifier: Apache-2.0
"""Fast bounded SAT sweep (<= 3s per query) for w22, w21, width=23 frames, #44 frames, and exception.py."""
import time, random, numpy as np
from pathlib import Path
from pysat.solvers import Solver
from minand_struct import encode, extract, evaluate, blocks_allowed

z = np.load(Path(__file__).resolve().parent / 'states_cache.npz')
v = z['v']
acc = {t: z[f'acc_{t}'] for t in range(11, 19)}
signs = {t: z[f'signs_{t}'] for t in range(11, 19)}
B = [(v >> i) & 1 for i in range(7)]  # B[0]=q15 .. B[6]=q21
w = {t + 9: 1 - signs[t] for t in range(11, 19)}

def sat(name, cols, tgt, k, allowed=None, budget=35000, seed=1):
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
        rem = budget
        while rem > 0:
            s.conf_budget(rem)
            res = s.solve_limited()
            if res is None:
                status = 'TIMEOUT'; break
            if not res:
                status = 'UNSAT'; break
            mdl = set(l for l in s.get_model() if l > 0)
            cand = extract(mdl, coef, n, 1, k)
            bad = [p for p in keys if p not in used and evaluate(cand, n, p) != pats[p]]
            if not bad:
                status = 'SAT'; prog = cand; break
            for p in bad[:12]:
                s.append_formula(row_clauses(p, pats[p])); used.add(p)
            rem = max(1, budget - s.accum_stats().get('conflicts', 0))
    dt = time.time() - t0
    print(f'{name:28s} n={n} keys={len(pats):3d} k={k}: {status:7s} ({dt:.2f}s)', flush=True)
    if prog:
        for p, y in pats.items():
            assert evaluate(prog, n, p) == y
        internal = {j - n for g in prog['gates'] for j in g['left'] + g['right'] if j >= n}
        print(f'   internal={sorted(internal)}', flush=True)
    return status, prog

a3_6 = {0:set(), 1:{0}, 2:{0,1}, 3:{0,1,2}, 4:{0,1,2}, 5:{0,1,2}}
a3_5 = {0:set(), 1:{0}, 2:{0,1}, 3:{0,1,2}, 4:{0,1,2}}
a3_7 = {0:set(), 1:{0}, 2:{0,1}, 3:{0,1,2}, 4:{0,1,2}, 5:{0,1,2}, 6:{0,1,2}}

print('=== 1. q18_last (3 temps), w22 (2-3 temps), w21 ===')
sat('q18_last_3temp_k6', [B[6],B[5],B[4],B[2],w[20],w[21],w[22],w[23]], B[3], 6, a3_6)
sat('w22_2temp_k6', [B[6],B[5],B[4],B[3],B[2],B[1],w[21]], w[22], 6, blocks_allowed(6))
sat('w22_3temp_k6', [B[6],B[5],B[4],B[3],B[2],B[1],w[21]], w[22], 6, a3_6)
sat('w22_3temp_k5', [B[6],B[5],B[4],B[3],B[2],B[1],w[21]], w[22], 5, a3_5)

g0, g1 = {}, {}
for i in range(len(v)):
    vi = int(v[i]); a = int(w[20][i]); b = int(w[21][i])
    if a == 0: g0[vi] = b
    else: g1[vi] = b
both = np.array([vi for vi in range(128) if vi in g0 and vi in g1], np.int64)
by = np.array([g0[int(vi)] ^ g1[int(vi)] for vi in both], np.int64)
Bboth = [(both >> i) & 1 for i in range(7)]
for k in (3, 4):
    st, _ = sat(f'w21_g1_k{k}', Bboth, by, k, None)
    if st == 'SAT': break
v0 = np.array(sorted(g0.keys()), np.int64)
y0 = np.array([g0[int(vi)] for vi in v0], np.int64)
Bv0 = [(v0 >> i) & 1 for i in range(7)]
for k in (4, 5):
    st, _ = sat(f'w21_g0_k{k}', Bv0, y0, k, None)
    if st == 'SAT': break
sat('w21_3temp_k7', [B[6],B[5],B[4],B[3],B[2],B[1],B[0],w[20]], w[21], 7, a3_7, budget=50000)

print('\n=== 2. width=23 BM_HEAD frames (3 free wires) ===')
for t, nv in [(16, 4), (15, 5), (14, 5), (13, 5)]:
    raw22 = (acc[t] >> 22) & 1
    prev_f = np.ones_like(v) if t == 16 else signs[t + 1]
    phys22 = raw22 ^ prev_f
    tgt = signs[t] ^ (0 if t == 16 else signs[t + 1])
    cols = [B[6 - i] for i in range(nv)] + [phys22]
    for k in (3, 4, 5):
        st, _ = sat(f'w23_frame{t}_k{k}', cols, tgt, k, None)
        if st == 'SAT': break

print('\n=== 3. #44 BM_HEAD frames ===')
for t, nm in [(16, 'frame16'), (15, 'frame15'), (14, 'frame14')]:
    raw23 = (acc[t] >> 23) & 1
    prev_f = np.ones_like(v) if t == 16 else signs[t + 1]
    phys23 = raw23 ^ prev_f
    tgt = signs[t] ^ (0 if t == 16 else signs[t + 1])
    cols = [B[6 - i] for i in range(4)] + [phys23]
    sat(f'w24_{nm}_k2', cols, tgt, 2, None)
sat('w24_frame_w23_k3', [B[6],B[5],B[4],B[3],B[2],w[22]], w[23], 3, None)

print('\n=== 4. Check exception.py even offsets (Clifford, 0 T!) for x=1,2,3 ===')
from numeric import frontend, main, reference
from hsearch import spec
x = np.arange(1, 4, dtype=np.int64)
t_ref, _ = reference(x)
h = spec(8, 13, 4, -3, 0)
for xi, ti in zip(x, t_ref):
    for off in range(8):
        goal = int((np.uint64(ti) - (np.uint64(off) << np.uint64(61))).view(np.int64))
        if goal <= 0: continue
        qi = (1 << 70) // goal // 2
        if 128 <= qi <= 255:
            p0 = (goal * (2 * qi + 1) // (1 << 43) - (1 << 27)) // 2
            p = np.arange(max(-262144, p0 - 1200), min(262144, p0 + 40), dtype=np.int64)
            u = 2 * p + h[(p >> 7) + 2048]
            y, r = main(qi, u)
            err = (y << 36) - goal
            ix = (np.abs(err) < (8 << 36)) & (u < 524288) & (u >= -524288) & ((u ^ p) >= 0) & (y < 1 << 26)
            if np.any(ix):
                best = np.argmin(np.abs(err[ix]))
                print(f'  x={xi} off={off} (even={off%2==0}): q={qi}, p={int(p[ix][best])}, err={int(err[ix][best])}')
