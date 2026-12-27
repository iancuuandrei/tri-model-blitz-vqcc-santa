# SPDX-License-Identifier: Apache-2.0
"""How far does one locked chunk relax? e2 against Gauss-Newton steps. Usage: converge.py <solution> <tree> <count> <steps> <itmax>"""
import femoco as f
import gn
import guard
import anneal
import progressive

import json
import sys
import time

import numpy as np

name, tree, count, steps, itmax = sys.argv[1], sys.argv[2], *map(int, sys.argv[3:6])
th, w, e, _ = anneal.start(name, tree)
P = progressive.Progressive(f.Ref(), th, w, e, 7)
base = P.val
P.freeze(count)
hist, t0 = [1e3 * P.val**0.5], time.time()
zero = np.zeros(P.theta.shape)
for k in range(1, steps + 1):
    warm = itmax > 100 and k <= 12  # a long solve overshoots right after rounding
    if not P.stage(zero, 60 if warm else itmax, tol=0.03 if itmax <= 100 or warm else 0.003):
        print('step rejected', k, P.damp)
        break
    hist.append(1e3 * P.val**0.5)
    if itmax > 100 or k in (1, 2, 3, 5, 8, 12, 20, 30, 45, 60, 80, 100, 130, 160, 200, 250, 300):
        price = (P.val - base) / count / (P.step**2 / 12)
        print(f"step {k:4d} e2 {hist[-1]:8.4f} mHa  price per angle {price:.2e}  damp {P.damp:.0e} cg {P.cg} {time.time() - t0:.0f}s", flush=True)
json.dump(dict(solution=name, tree=tree, count=count, itmax=itmax, e2_mHa=hist), open(guard.WORK / f"converge-{name}-{tree}-{count}-cg{itmax}.json", "w"))
