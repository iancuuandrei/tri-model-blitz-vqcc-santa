# SPDX-License-Identifier: Apache-2.0
"""Check if BM_HEAD frame16/15/14 have k=2 SAT circuits on exact reachable care sets."""
import numpy as np
from pathlib import Path
from pysat.solvers import Solver
from minand_struct import encode

z = np.load(Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_end_main_sub59k\research\states_cache.npz"))
v = z["v"]; acc = {t: z[f"acc_{t}"] for t in range(11, 19)}; signs = {t: z[f"signs_{t}"] for t in range(11, 19)}
B = [(v >> i) & 1 for i in range(7)]
w = {t + 9: 1 - signs[t] for t in range(11, 19)}

for t in (16, 15, 14):
    r_t = (acc[t] >> 23) & 1
    tgt = w[t + 9] ^ w[t + 10]
    cols = [B[6], B[5], B[4], B[3], r_t]
    pats = {tuple(int(c[i]) for c in cols): (int(tgt[i]),) for i in range(len(v))}
    base, coef, rc = encode(pats, 5, 1, 2, ret_rows=True)
    with Solver(name="cadical195", bootstrap_with=base) as sol:
        for pk, pv in pats.items(): sol.append_formula(rc(pk, pv))
        r = sol.solve()
        print(f"frame{t} (5-in, keys={len(pats)}) k=2: {'SAT' if r else 'UNSAT'}", flush=True)
