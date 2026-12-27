"""Test if lift_neg has a 3-AND circuit where output 1 (high[1]) uses ONLY gate 0 (a),
and output 0 (high[0]) uses ONLY gate 0, gate 1 (reads at most gate 0), gate 2 (reads at most gate 0)!
If SAT -> ZERO hidden temporaries -> release() costs 0.00 T instead of 0.50 T (-0.50 T in LIFT!!)!
"""
import sys, time
sys.path.insert(0, "/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_q36_front_ho_sub59k/work_cr")
sys.path.insert(0, "/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_q36_front_ho_sub59k/work_cr/vendor")
import numpy as np
from pysat.solvers import Solver
from minand_struct import encode, extract, evaluate
from formulae import lift_neg
from folded import correction

p = np.arange(-262144, 262144, dtype=np.int64)
t = p >> 7
y = 2 * p + correction()[t + 2048]
keep = (y < 524288) & (y >= -524288) & ((y ^ p) >= 0)
tk = t[keep]; yk = y[keep]
k_lift = (yk >> 8) - tk
c0 = k_lift & 1; c1 = (k_lift >> 1) & 1
s_t = (tk >> 11) & 1
f0 = ((tk >> 8) & 1) ^ s_t; f1 = ((tk >> 9) & 1) ^ s_t; f2 = ((tk >> 10) & 1) ^ s_t
f3 = ((tk >> 7) & 1) ^ s_t; L6 = (yk >> 7) & 1

for label, cols_list in [
    ("5-var (c0,c1,z0,z1,z2)", [c0, c1, f0, f1, f2]),
    ("6-var (+z3)", [c0, c1, f0, f1, f2, f3]),
    ("7-var (+z3,L6)", [c0, c1, f0, f1, f2, f3, L6]),
]:
    n = len(cols_list)
    pats = {}
    for i in range(len(tk)):
        u = tuple(int(c[i]) for c in cols_list)
        if u not in pats:
            pats[u] = evaluate(lift_neg, 5, u[:5])
    # Allowed: gate 0 reads inputs; gate 1 reads inputs+g0; gate 2 reads inputs+g0
    # EXTRA CONSTRAINT: output 1 (high[1]) does NOT use gate 1 or gate 2! (Only gate 0!)
    # That way high[1] stores gate 0 (up to affine), and gate 1, gate 2 both read ONLY high[1] + inputs,
    # so release() erases high[0] with 0 cand_compute (just CZ(gate1, m) + CZ(gate2, m) = 0.00 T!!)!
    cls, coef = encode(pats, n, 2, 3, allowed={0: set(), 1: {0}, 2: {0}})
    # Forbid output 1 from reading gate 1 (index 1+n+1) or gate 2 (index 1+n+2)!
    cls.append([-coef[("o", 1, 1 + n + 1)]])
    cls.append([-coef[("o", 1, 1 + n + 2)]])
    t0 = time.time()
    with Solver(name="cadical195", bootstrap_with=cls) as s:
        sat = s.solve()
        print(f"[{label}] 0-release-cost lift_neg (-0.50 T!): {'SAT!!' if sat else 'UNSAT'} ({time.time()-t0:.2f}s)", flush=True)
        if sat:
            mdl = set(l for l in s.get_model() if l > 0)
            prog = extract(mdl, coef, n, 2, 3)
            assert all(evaluate(prog, n, a) == b for a, b in pats.items())
            print("  PROG:", prog, flush=True)
            break
