# SPDX-License-Identifier: Apache-2.0
"""Fast top-down SAT synthesis for endpoint restore orders AND factored w21(v, w20)."""
import time, numpy as np
from pathlib import Path
from minand_struct import solve_cegar
from prefix import compact, anf

z = np.load(Path(__file__).resolve().parent / 'states_cache.npz')
v = z['v']
signs = {t: z[f'signs_{t}'] for t in range(11, 19)}
B = [v >> i & 1 for i in range(7)] # B[0]=q15 .. B[6]=q21
w = {t + 9: 1 - signs[t] for t in range(11, 19)}

def sat_test(name, cols, tgt, ks):
    pats = {}
    for i in range(len(tgt)):
        pats[tuple(int(c[i]) for c in cols)] = (int(tgt[i]),)
    for k in ks:
        t0 = time.time()
        prog, used = solve_cegar(pats, len(cols), 1, k, 'cadical195')
        print(f'SAT {name:30s} n={len(cols)} keys={len(pats):3d} k={k}: {"SAT" if prog else "UNSAT"} ({time.time()-t0:.2f}s)', flush=True)
        if prog:
            print('  ', prog, flush=True)
        else:
            break

# 1. Test q18(q21,q20,q19,q17,w20..w23) top-down (note: 8 inputs, 95 keys, deg 4!)
sat_test('q18(q21,q20,q19,q17,w20..23)', [B[6], B[5], B[4], B[2], w[20], w[21], w[22], w[23]], B[3], [5, 4, 3])
# 2. Test q19(q17,w20..w25) top-down (7 inputs, 95 keys, deg 4!)
sat_test('q19(q17,w20..25)', [B[2], w[20], w[21], w[22], w[23], w[24], w[25]], B[4], [5, 4])
# 3. Test q19(q21,q20,q17,w20..w24) top-down (8 inputs, 95 keys, deg 4!)
sat_test('q19(q21,q20,q17,w20..24)', [B[6], B[5], B[2], w[20], w[21], w[22], w[23], w[24]], B[4], [5, 4])
# 4. Also check q18(q17, w20..w25) (current #44 has 6 gates -> check k=5!)
sat_test('q18(q17,w20..25)', [B[2], w[20], w[21], w[22], w[23], w[24], w[25]], B[3], [5])
# 5. Also check factored w21(v, w20) = g0(v) ^ (w20 & g1(v))!
w20 = w[20]; w21 = w[21]
g0 = {}
g1 = {}
for i in range(len(v)):
    vi = int(v[i]); a = int(w20[i]); b = int(w21[i])
    if a == 0: g0[vi] = b
    else: g1[vi] = b
# For each v in 0..127: if both a=0 and a=1 exist, f1[v] = g0[v]^g1[v], f0[v] = g0[v]
# If only a=0 exists: f0[v] = g0[v], f1[v] = don't-care!
# If only a=1 exists: f0[v] ^ f1[v] = g1[v]!
only0 = [vi for vi in range(128) if vi in g0 and vi not in g1]
only1 = [vi for vi in range(128) if vi in g1 and vi not in g0]
both  = [vi for vi in range(128) if vi in g0 and vi in g1]
diff  = [vi for vi in both if g0[vi] != g1[vi]]
same  = [vi for vi in both if g0[vi] == g1[vi]]
print(f'\nw21 structure: only0={len(only0)}, only1={len(only1)}, both={len(both)} (diff={len(diff)}, same={len(same)})', flush=True)
# Check ANF of g1(v) (where care = both, target = g0[v]^g1[v])!
bv = np.array(both, np.int64)
by = np.array([g0[vi] ^ g1[vi] for vi in both], np.int64)
Bboth = [(bv >> i) & 1 for i in range(7)]
p1 = anf(Bboth, by, 7)
print(f'g1(v) on {len(both)} care keys: deg={max(map(len, p1))}', flush=True)
# Test SAT for g1(v) (care=both, 63 keys!)
sat_test('w21_g1(v)', Bboth, by, [4, 3, 2])
