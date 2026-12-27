# SPDX-License-Identifier: Apache-2.0
"""Fit the saturating price phi(H) = H / (1 + H / W0) to measured locking increments, then search trees for it."""
import femoco as f
import guard
import gn
import trees
import tree_search

import json
import re
import time

import numpy as np

STEP2 = (2 * np.pi / 128) ** 2 / 12
name = "cold43"
z = np.load(guard.WORK / f"cont-{name}.npz")
u = gn.kern.frames(z["theta"], z["edges"], False)[0]
prob = gn.Problem(f.Ref(), z["edges"])
prob.value(z["theta"], z["w"], grad=True)
s = prob.diagonal()[1].astype(float)
np.save(guard.WORK / f"s-{name}.npy", s)


def stiff(edges):
    return (f.amplitudes(u, edges) ** 2 * 4 * s[:, None] ** 2).ravel()


def phi(H, W0):
    return H / (1 + H / W0)


def log_of(path):
    out = [(0, 13.13)]
    for line in open(path):
        m = re.match(r"\s*frozen\s+(\d+)\s+rounded\s+\S+ ->\s+(\S+) mHa", line)
        if m:
            out.append((int(m[1]), float(m[2])))
    return np.array(out)


uu, ss, _ = trees.rows_of(name)
fam = trees.family(uu, ss)
fam["rate"] = np.load(guard.WORK / f"tree-rate-{name}.npy")
for lin in (100, 300, 1000, 3000, 10000):
    fam[f"mix{lin}"] = np.load(guard.WORK / f"tree-mix{lin}-{name}.npy")
print("trees", list(fam))
for run, tree in (("pr-cold43-hub43", "hub43"), ("pr-cold43-rate-cold43", "rate")):
    L = log_of(guard.LOGS / f"{run}.log")
    H = np.sort(stiff(fam[tree]))[::-1]
    print(run)
    for (n0, a), (n1, b) in zip(L[:-1], L[1:]):
        n0, n1 = int(n0), int(n1)
        inc = (b * b - a * a) * 1e-6 / STEP2 / (n1 - n0)
        print(f"  ranks {n0:6d}-{n1:6d}  H range {H[n0]:.1e} .. {H[n1 - 1]:.1e}  mean H {H[n0:n1].mean():.2e}  measured price per angle {inc:.2e}  ratio {inc / H[n0:n1].mean():.4f}")
out = {}
for W0 in (3e-5, 1e-4, 2e-4, 5e-4):
    ref = phi(stiff(fam["starter"]), W0).sum()
    row = {k: float((phi(stiff(e), W0).sum() / ref) ** 0.5) for k, e in fam.items()}
    out[W0] = row
    print(f"W0 {W0:.0e} starter quantization part {1e3 * (ref * STEP2) ** 0.5:.1f} mHa; ratios to starter:", {k: round(v, 3) for k, v in sorted(row.items(), key=lambda t: t[1])})
for W0 in (3e-5, 1e-4, 2e-4, 5e-4):
    t0, best = time.time(), None
    for seed, start in enumerate((trees.starter(), fam["mix1000"], fam["guarded"], fam["hub43"])):
        e, c = tree_search.search(u, s, sat=W0, start=start, kicks=15, seed=seed)
        if best is None or c < best[1]:
            best = (e, c)
    fam[f"sat{W0:.0e}"] = best[0]
    np.save(guard.WORK / f"tree-sat{W0:.0e}-{name}.npy", best[0])
    print(f"search W0 {W0:.0e}:", {f"{w:.0e}": round(float((phi(stiff(best[0]), w).sum() / phi(stiff(fam['starter']), w).sum()) ** 0.5), 3) for w in (3e-5, 1e-4, 2e-4, 5e-4)}, f"log ratio {2 ** ((np.log2(stiff(best[0]) + trees.FLOOR).mean() - np.log2(stiff(fam['starter']) + trees.FLOOR).mean()) / 2):.3f}", f"[{time.time() - t0:.0f}s]", flush=True)
