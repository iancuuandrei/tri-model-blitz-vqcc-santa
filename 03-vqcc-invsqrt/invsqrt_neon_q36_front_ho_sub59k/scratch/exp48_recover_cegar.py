"""CEGAR synthesis on RECOVER (carry[1] in HO) using work_cr/minand_struct.py + cadical195!
Tests:
  A) carry_pair difference with allowed={0:set(), 1:set(), 2:{1}} -> eliminates 0.50 T cand_compute (8.50 -> 8.00 T!)
  B) res_f0 base (58 patterns, 6 vars) at k=3 (currently k=4 -> saves -1.00 T if SAT!)
  C) Full 7-var carry[1](z0..z4, L6, c0) (113 patterns) at k=6, k=7 with 5-clean-wire structure -> 6.00 or 7.00 T (-1.50..-2.50 T!)
  D) Check if carry[1] has even simpler circuit if we include T[6] or L[5] (8 vars).
"""
import sys, time
sys.path.insert(0, "/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_q36_front_ho_sub59k/work_cr")
sys.path.insert(0, "/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_q36_front_ho_sub59k/work_cr/vendor")
import numpy as np
from minand_struct import solve_cegar, evaluate, blocks_allowed
from formulae import res_f0, res_d
from residue import carry_pair
from folded import correction
from scale import cols

def hidden(u, g):
    v = list(u)
    for o in g['gates']:
        a, b = [sum(v[i] for i in o[j]) & 1 for j in ('left', 'right')]
        v.append(a & b)
    return v

# Exact care set from synth_difference.py
p = np.arange(-262144, 262144, dtype=np.int64)
t = p >> 7
y = 2 * p + correction()[t + 2048]
keep = (y < 524288) & (y >= -524288) & ((y ^ p) >= 0)
k = (y >> 8) - t
z = cols(((y >> 8) ^ (y >> 23)) >> 6, 5) + [y >> 7 & 1, k & 1]
codes = sum(x[keep] << j for j, x in enumerate(z))
c1_arr = (k[keep] >> 1) & 1

full7 = {}
base6 = {}
diff_pairs = {}
for idx_c in np.unique(codes).tolist():
    mask = (codes == idx_c)
    vals = np.unique(c1_arr[mask])
    assert len(vals) == 1
    out_bit = int(vals[0])
    x7 = tuple((idx_c >> j) & 1 for j in range(7))  # (z0,z1,z2,z3,z4, L6, c0)
    full7[x7] = (out_bit,)
    x6 = tuple((idx_c >> j) & 1 for j in [0, 1, 2, 3, 4, 6])
    if (idx_c >> 5) & 1 == 0:
        base6[x6] = (out_bit,)
    else:
        args = tuple(hidden(x6, res_f0)[:-1])  # 6 inputs + 3 base products = 9 vars
        diff_pairs[args] = (out_bit ^ evaluate(res_f0, 6, x6)[0],)

print(f"Care sets: full7={len(full7)}, base6={len(base6)}, diff_pairs={len(diff_pairs)}", flush=True)

# TEST A: 3-product diff with NO dependency of f (gate 1) on e (gate 0) -> 0 cand_compute! (-0.50 T!)
for name, allowed in [
    ("A1: e,f indep; g reads f only (0 cand, 8.00 T!)", {0: set(), 1: set(), 2: {1}}),
    ("A2: e,f,g all indep (0 cand, 8.00 T!)", {0: set(), 1: set(), 2: set()}),
    ("A3: 2-product diff any DAG (-1.50 T -> 7.00 T!)", {0: set(), 1: {0}}),
]:
    k_gates = len(allowed)
    t0 = time.time()
    prog, nused = solve_cegar(diff_pairs, 9, 1, k_gates, 'cadical195', start=30, add=8, seed=1, allowed=allowed)
    dt = time.time() - t0
    print(f"[{name}] k={k_gates}: {'SAT' if prog else 'UNSAT'} (used={nused}, {dt:.2f}s)", flush=True)
    if prog:
        assert all(evaluate(prog, 9, a) == b for a, b in diff_pairs.items())
        print("  PROG:", prog, flush=True)

# TEST B: base6 (58 patterns, 6 vars) at k=3 (currently k=4 -> saves -1.00 T!)
t0 = time.time()
prog, nused = solve_cegar(base6, 6, 1, 3, 'cadical195', start=32, add=8, seed=1, allowed={0: set(), 1: {0}, 2: {0, 1}})
print(f"[B: base6 k=3 any DAG]: {'SAT' if prog else 'UNSAT'} (used={nused}, {time.time()-t0:.2f}s)", flush=True)
if prog:
    print("  PROG:", prog, flush=True)

# TEST C: Full 7-var carry[1] at k=6 and k=7 with 5-clean-wire structure!
# With 5 clean wires (t0..t4): gates 0..4 any DAG, gates 5..k-1 accumulate directly onto target via CCX!
for name, k_g, allowed in [
    ("C1: full7 k=6 (4 clean + 2 CCX -> 6.00 T!)", 6, {0:set(), 1:{0}, 2:{0,1}, 3:{0,1,2}, 4:{0,1,2,3}, 5:{0,1,2,3}}),
    ("C2: full7 k=6 (5 clean + 1 CCX -> 6.00 T!)", 6, {i: set(range(i)) for i in range(6)}),
    ("C3: full7 k=7 blocks_allowed (2 clean -> 7.00 T!)", 7, blocks_allowed(7)),
    ("C4: full7 k=7 (5 clean + 2 CCX -> 7.00 T!)", 7, {0:set(), 1:{0}, 2:{0,1}, 3:{0,1,2}, 4:{0,1,2,3}, 5:{0,1,2,3,4}, 6:{0,1,2,3,4}}),
]:
    t0 = time.time()
    prog, nused = solve_cegar(full7, 7, 1, k_g, 'cadical195', start=36, add=8, seed=1, allowed=allowed)
    dt = time.time() - t0
    print(f"[{name}]: {'SAT' if prog else 'UNSAT'} (used={nused}, {dt:.2f}s)", flush=True)
    if prog:
        assert all(evaluate(prog, 7, a) == b for a, b in full7.items())
        print("  PROG:", prog, flush=True)
        break
