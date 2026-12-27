# SPDX-License-Identifier: Apache-2.0
"""Test 4-T w23 (in-place degree-2 on q18/q19/q20) and 6-T joint (w23,w24,w25) for END.digits."""
import numpy as np, time
from pathlib import Path
from pysat.solvers import Solver
from minand_struct import encode, extract, evaluate

z = np.load(Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_end_main_sub59k\research\states_cache.npz"))
v = z["v"]; signs = {t: z[f"signs_{t}"] for t in range(11, 19)}
B = [(v >> i) & 1 for i in range(7)]  # B[0]=q15..B[6]=q21
w = {t + 9: 1 - signs[t] for t in range(11, 19)}

# Inputs: x0=q21, x1=q20, x2=q19, x3=q18, x4=q17, x5=w22 (n=6)
# Outputs: y0=w23, y1=w24, y2=w25 (m=3)
cols = [B[6], B[5], B[4], B[3], B[2], w[22]]
tgts = [w[23], w[24], w[25]]
pats = {}
for i in range(len(v)):
    pats[tuple(int(c[i]) for c in cols)] = tuple(int(t[i]) for t in tgts)
print(f"Joint (w23,w24,w25) on 6 inputs: {len(pats)} care keys", flush=True)

# Test 1: 4-T w23 where g0 is computed IN-PLACE onto q_d (q18=3, q19=2, or q20=1) without reading q_d!
# Then g0 is degree-2 on remaining inputs -> CZ-repayable for 0.00 T in restore()!
# Later gates t=1,2,3 and output read q_d' = q_d ^ g0 as a unit (coef(q_d) == coef(g0)),
# OR wait: they can also read g0 ONLY if we didn't overwrite q_d, which is why coef(q_d) == coef(g0) models in-place!
# Gate 1 goes on w (clean temp), gates 2,3 go directly into z (w23) as CCX (so gate 3 doesn't read gate 2)!
pats_w23 = {k: (val[0],) for k, val in pats.items()}
for skip_idx, nm in [(3, "q18"), (2, "q19"), (1, "q20")]:
    t0 = time.time()
    base, coef, rc = encode(pats_w23, 6, 1, 4, ret_rows=True)
    # Gate 0 must NOT read skip_idx
    base.append([-coef[(0, "L", skip_idx)]])
    base.append([-coef[(0, "R", skip_idx)]])
    # Gates 1,2,3 and output read (q_d ^ g0) as a unit
    for t in (1, 2, 3):
        for side in "LR":
            cq = coef[(t, side, skip_idx)]
            cg = coef[(t, side, 6 + 0)]
            base.extend([[-cq, cg], [cq, -cg]])
    coq = coef[("o", 0, 1 + skip_idx)]
    cog = coef[("o", 0, 1 + 6 + 0)]
    base.extend([[-coq, cog], [coq, -cog]])
    # Gate 3 does not read gate 2 (both go directly into z!)
    for side in "LR":
        base.append([-coef[(3, side, 6 + 2)]])
    with Solver(name="cadical195", bootstrap_with=base) as sol:
        for pk, pv in pats_w23.items():
            sol.append_formula(rc(pk, pv))
        sol.conf_budget(200000)
        r = sol.solve_limited()
        st = "SAT" if r is True else ("UNSAT" if r is False else "TIMEOUT")
        print(f"w23 4-T ZERO-EXTRA-REPAY (g0 in-place on {nm}): {st} ({time.time()-t0:.2f}s)", flush=True)
        if r is True:
            prog = extract({l for l in sol.get_model() if l > 0}, coef, 6, 1, 4)
            print("  PROG:", prog, flush=True)

# Test 2: Joint (w23, w24, w25) k=6 unrestricted (just to see the exact 6-AND structure!)
t0 = time.time()
base, coef, rc = encode(pats, 6, 3, 6, ret_rows=True)
with Solver(name="cadical195", bootstrap_with=base) as sol:
    for pk, pv in pats.items():
        sol.append_formula(rc(pk, pv))
    sol.conf_budget(300000)
    r = sol.solve_limited()
    st = "SAT" if r is True else ("UNSAT" if r is False else "TIMEOUT")
    print(f"Joint (w23,w24,w25) k=6 unrestricted: {st} ({time.time()-t0:.2f}s)", flush=True)
    if r is True:
        prog = extract({l for l in sol.get_model() if l > 0}, coef, 6, 3, 6)
        print("  PROG:", prog, flush=True)
