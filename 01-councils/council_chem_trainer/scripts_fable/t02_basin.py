"""t02 -- converge a continuous basin for the quantisation lab and save it.

usage: python t02_basin.py DESIGN seconds seed [C]      DESIGN in U, S2, S3
LM-CG on (U, W), then exact weight solve; saves cache/basin_{DESIGN}_s{seed}.npz (U, W, tie, e_mHa).
"""
import sys
import time

import tlab as T
import numpy as np

name, secs, seed = sys.argv[1], float(sys.argv[2]), int(sys.argv[3])
C = int(sys.argv[4]) if len(sys.argv) > 4 else 15
m = T.load_m(24)
tie = {"U": T.unshared(6, 40), "S2": T.subset2(6, 40), "S3": T.subset3(6, 40)}[name]
md = T.Model(m, tie, C)
P = T.ProbU(md)
U, W = md.random_init(1000 * seed + 17)
t0 = time.time()
h = []
x, f = T.lmcg(P, P.join(U, W), 10 ** 6, lam=1e-2, cg_max=60, cg_tol=0.03, tmax=secs, hist=h, verbose=100)
U, W = P.split(x)
U, W = U.copy(), W.copy()
print(f"{name} seed {seed}: LM-CG {len(h)} its, e2 = {1e3 * np.sqrt(f):.4f} mHa, {time.time() - t0:.0f}s", flush=True)
Ws, fs, sw = md.w_solve(U, W, sweeps=400, tol=1e-13)
print(f"exact weight solve: {1e3 * np.sqrt(fs):.4f} mHa ({sw} sweeps)", flush=True)
if fs < f:
    W, f = Ws, fs
x, f = T.lmcg(P, P.join(U, W), 300, lam=1e-3, cg_max=80, cg_tol=0.02, tmax=0.25 * secs)
U, W = P.split(x)
g = P.fg(x)[1]
print(f"final e2 = {1e3 * np.sqrt(f):.4f} mHa, |grad| = {np.linalg.norm(g):.3e}", flush=True)
np.savez(T.CACHE / f"basin_{name}_s{seed}.npz", U=U, W=W, tie=tie, e_mHa=1e3 * np.sqrt(f))
