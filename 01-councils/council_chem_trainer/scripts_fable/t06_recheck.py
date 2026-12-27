"""t06 -- converged lab capacities with the block-preconditioned L-BFGS (corrects council_chem Round 1/2 lab numbers).

Shapes: U(6,40,15), S2(6,40,15), S3(6,40,15), U(3,40,30) (same #distinct as S2), U(2,40,40) (same #distinct as S3).
Saves the best basin of each tied design for the quantisation lab.

usage: python t06_recheck.py seconds seeds
"""
import sys

import tlab as T
import numpy as np

secs = float(sys.argv[1])
seeds = [int(s) for s in sys.argv[2].split(",")]
only = sys.argv[3].split(",") if len(sys.argv) > 3 else None
m = T.load_m(24)
shapes = {"U(6,40,15)": (T.unshared(6, 40), 15), "S2(6,40,15)": (T.subset2(6, 40), 15), "S3(6,40,15)": (T.subset3(6, 40), 15),
          "U(3,40,30)": (T.unshared(3, 40), 30), "U(2,40,40)": (T.unshared(2, 40), 40)}
out = {"seconds": secs, "rows": []}
for name, (tie, C) in shapes.items():
    if only and name not in only:
        continue
    best = None
    vals = []
    for seed in seeds:
        md = T.Model(m, tie, C)
        P = T.ProbU(md)
        U, W = md.random_init(1000 * seed + 17)
        h = []
        x, f = T.plbfgs(P, P.join(U, W), 10 ** 7, tmax=secs, hist=h)
        U, W = P.split(x)
        Ws, fs, _ = md.w_solve(U, W.copy(), sweeps=300, tol=1e-13)
        if fs < f:
            W, f = Ws, fs
        e = 1e3 * float(np.sqrt(f))
        half = 1e3 * float(np.sqrt(min(v for _, t, v in h if t <= 0.5 * secs)))
        vals.append(e)
        print(f"{name} seed {seed}: {e:.3f} mHa  (at half budget {half:.3f}; {len(h)} its)", flush=True)
        if best is None or e < best[0]:
            best = (e, U.copy(), W.copy())
    out["rows"].append({"shape": name, "n_distinct": int(tie.max()) + 1, "e_mHa": vals, "best": min(vals)})
    T.dump("t06_recheck.json", out)
    if name.startswith("S"):
        np.savez(T.CACHE / f"basin_{name[:2]}_p.npz", U=best[1], W=best[2], tie=tie, e_mHa=best[0])
print("done")
