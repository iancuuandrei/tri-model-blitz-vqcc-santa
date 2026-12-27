# SPDX-License-Identifier: Apache-2.0
"""Find exact 6-AND joint (w23, w24, w25) DAG using fast CEGAR (solve_cegar) and inspect wire schedule."""
import numpy as np, time
from pathlib import Path
from minand_struct import solve_cegar

z = np.load(Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_end_main_sub59k\research\states_cache.npz"))
v = z["v"]; signs = {t: z[f"signs_{t}"] for t in range(11, 19)}
B = [(v >> i) & 1 for i in range(7)]
w = {t + 9: 1 - signs[t] for t in range(11, 19)}

cols = [B[6], B[5], B[4], B[3], B[2], w[22]]
tgts = [w[23], w[24], w[25]]
pats = {}
for i in range(len(v)):
    pats[tuple(int(c[i]) for c in cols)] = tuple(int(t[i]) for t in tgts)

t0 = time.time()
prog, used = solve_cegar(pats, 6, 3, 6, "cadical195", start=20, add=6, seed=1)
print(f"Joint (w23,w24,w25) k=6 CEGAR: {'SAT' if prog else 'UNSAT'} ({time.time()-t0:.2f}s, {used} rows)", flush=True)
if prog:
    names = ["q21", "q20", "q19", "q18", "q17", "w22"] + [f"g{i}" for i in range(6)]
    for i, g in enumerate(prog["gates"]):
        L = "^".join(names[j] for j in g["left"])
        R = "^".join(names[j] for j in g["right"])
        print(f"  g{i} = ({L}) & ({R})")
    for o, nm in enumerate(["w23", "w24", "w25"]):
        out = "^".join("1" if j < 0 else names[j] for j in prog["outputs"][o])
        print(f"  {nm} = {out}")
