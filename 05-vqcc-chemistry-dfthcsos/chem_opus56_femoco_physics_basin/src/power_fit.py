# SPDX-License-Identifier: Apache-2.0
"""Fit price(H) = c H^p to every locking increment on record, then search trees for sum H^p."""
import femoco as f
import guard
import gn
import trees
import tree_search

import re
import time

import numpy as np
from scipy.optimize import least_squares

STEP2 = (2 * np.pi / 128) ** 2 / 12
name = "cold43"
z = np.load(guard.WORK / f"cont-{name}.npz")
u = gn.kern.frames(z["theta"], z["edges"], False)[0]
s = np.load(guard.WORK / f"s-{name}.npy")
stiff = lambda e: (f.amplitudes(u, e) ** 2 * 4 * s[:, None] ** 2).ravel()
uu, ss, _ = trees.rows_of(name)
fam = trees.family(uu, ss)
fam["rate"] = np.load(guard.WORK / f"tree-rate-{name}.npy")
fam["sat"] = np.load(guard.WORK / f"tree-sat1e-04-{name}.npy")
for lin in (300, 1000, 10000):
    fam[f"mix{lin}"] = np.load(guard.WORK / f"tree-mix{lin}-{name}.npy")


def log_of(path):
    out = [(0, 13.1305)]
    for line in open(path):
        m = re.match(r"\s*frozen\s+(\d+)\s.*->\s+(\S+) mHa", line)
        if m:
            out.append((int(m[1]), float(m[2])))
    return out


RUNS = dict(short_hub43=("pr-cold43-hub43", "hub43"), short_rate=("pr-cold43-rate-cold43", "rate"), short_sat=("pr-sat1e-04-cold43-pool1", "sat"), long_rate=("pr-long-rate", "rate"))
print("power law fits, price = c H^p")
P = {}
for key, (run, tree) in RUNS.items():
    L, H = log_of(guard.LOGS / f"{run}.log"), np.sort(stiff(fam[tree]))[::-1]
    inc = np.array([(b[1] ** 2 - a[1] ** 2) * 1e-6 / STEP2 for a, b in zip(L[:-1], L[1:])])
    seg = [(a[0], b[0]) for a, b in zip(L[:-1], L[1:])]
    model = lambda q: np.array([np.sum(np.minimum(np.exp(q[0]) * H[a:b] ** q[1], H[a:b])) for a, b in seg])
    r = least_squares(lambda q: (model(q) - inc) / np.sqrt(inc.clip(1e-4) * inc.sum()), [np.log(1e-3), 0.5])
    P[key] = (float(np.exp(r.x[0])), float(r.x[1]))
    print(f"  {key:12s} c {np.exp(r.x[0]):.2e} p {r.x[1]:.3f}  sum of prices measured {inc.sum():.3f} fitted {model(r.x).sum():.3f}  increments", [f"{x:.3f}" for x in inc], "fit", [f"{x:.3f}" for x in model(r.x)])
for p in (0.4, 0.55, 0.7):
    t0, best = time.time(), None
    for seed, start in enumerate((trees.starter(), fam["mix1000"], fam["guarded"], fam["hub43"], fam["rate"])):
        e, c = tree_search.search(u, s, floor=1e-9, sat=-p, start=start, kicks=15, seed=seed)
        if best is None or c < best[1]:
            best = (e, c)
    fam[f"pow{p}"] = best[0]
    np.save(guard.WORK / f"tree-pow{p}-{name}.npy", best[0])
    print("search p", p, f"{time.time() - t0:.0f}s", flush=True)
for p in (0.4, 0.55, 0.7):
    ref = np.sum(stiff(fam["starter"]) ** p)
    print(f"p {p}: quantization part relative to the starter tree", {k: round(float((np.sum(stiff(e) ** p) / ref) ** 0.5), 3) for k, e in sorted(fam.items(), key=lambda t: np.sum(stiff(t[1]) ** p))})
