"""t10 -- 'standard' end-to-end baseline, stage 1: joint Adam on (U, W) from the same random start (cosine lr),
saved as cache/basin_{design}_adam.npz; stage 2 is `t03_quant.py {design}_adam 7 80 8 adam_sin pl`."""
import sys
import time

import tlab as T
import numpy as np

name, secs, seed = sys.argv[1], float(sys.argv[2]), int(sys.argv[3])
m = T.load_m(24)
tie = {"U": T.unshared(6, 40), "S2": T.subset2(6, 40), "S3": T.subset3(6, 40)}[name]
md = T.Model(m, tie, 15)
P = T.ProbU(md)
U, W = md.random_init(1000 * seed + 17)
x = P.join(U, W)
mom = np.zeros_like(x)
vel = np.zeros_like(x)
t0 = time.time()
total = int(secs / 0.009)
best = (np.inf, x)
for k in range(1, total + 1):
    f, g, _ = P.fg(x)
    if f < best[0]:
        best = (f, x.copy())
    mom = 0.9 * mom + 0.1 * g
    vel = 0.999 * vel + 0.001 * g * g
    lr = 0.01 * 0.5 * (1 + np.cos(np.pi * k / total))
    x = P.retract(x, -lr * (mom / (1 - 0.9 ** k)) / (np.sqrt(vel / (1 - 0.999 ** k)) + 1e-12))
    if time.time() - t0 > secs:
        break
U, W = P.split(best[1])
print(f"Adam {k} steps: e2 = {1e3 * np.sqrt(best[0]):.3f} mHa", flush=True)
np.savez(T.CACHE / f"basin_{name}_adam.npz", U=U, W=W, tie=tie, e_mHa=1e3 * np.sqrt(best[0]))
