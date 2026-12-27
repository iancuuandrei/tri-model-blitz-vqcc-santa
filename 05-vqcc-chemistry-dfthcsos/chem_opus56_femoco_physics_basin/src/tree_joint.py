# SPDX-License-Identifier: Apache-2.0
"""Trees searched on the two-body rows together with the 76 one-body rows.

Part 1 checks which one-body functional predicts the measured e1 of the nine trees in tree_candidates.jsonl.
Part 2 searches with the one-body rows repeated m times and prints both prices.
Usage: tree_joint.py [m,m,...]
"""
import guard
import femoco as f
import trees
import tree_search

import json
import sys

import numpy as np

H0, POW = 2.6e-8, 0.615
ham = np.load(guard.WORK / "hamiltonian.npz")


def unpack(v):
    I, J = np.tril_indices(76)
    m = np.zeros((76, 76))
    m[I, J] = m[J, I] = v / np.sqrt(2.0 - (I == J))
    return m


ev, vec = np.linalg.eigh(ham["base"] + unpack(ham["M"] @ ham["dens"]))
v1, s1 = vec.T.copy(), abs(ev) / np.sqrt(2.0)  # 4 s^2 a^2 = 2 e^2 a^2 is the one-body curvature
price = lambda H, p=POW: H / (1.0 + (H / H0) ** (1.0 - p))
H1 = lambda e: f.amplitudes(v1, e) ** 2 * 4 * s1[:, None] ** 2
names = ["9_127_45", "10_127_41", "11_127_37", "12_127_36"]
z = [np.load(guard.WORK / f"fit-{n}.npz") for n in names]
u2, s2 = np.concatenate([a["u"] for a in z]), np.concatenate([a["s"] for a in z])
two = lambda e: float(price(f.amplitudes(u2, e) ** 2 * 4 * s2[:, None] ** 2).sum())
base2, base1 = two(trees.starter()), float(price(H1(trees.starter())).sum())

rows = [json.loads(x) for x in open(guard.WORK / "tree_candidates.jsonl")]
load = lambda n: trees.starter() if n == "starter" else np.load(guard.WORK / f"tree-{n}.npy")
print("|e_j| quantiles", np.quantile(abs(ev), [0, .25, .5, .75, 1]).round(4), "sum", abs(ev).sum().round(3))
e1 = np.array([r["e1"] for r in rows])
print("measured e1", e1.round(2))
for tag, g in {"linear": lambda H: H, "pow .8": lambda H: price(H, .8), "pow .615": price, "pow .4": lambda H: price(H, .4), "pow .2": lambda H: price(H, .2),
               "log": lambda H: np.log(H + 1e-9), "count H>1e-4": lambda H: (H > 1e-4) * 1.0, "count H>1e-3": lambda H: (H > 1e-3) * 1.0,
               "count H>1e-5": lambda H: (H > 1e-5) * 1.0}.items():
    c = np.array([float(g(H1(load(r["tree"]))).sum()) for r in rows])
    print(f"{tag:13s} corr with e1^2 {np.corrcoef(c, e1 ** 2)[0, 1]:+.3f}, without the starter {np.corrcoef(c[1:], e1[1:] ** 2)[0, 1]:+.3f} | ratio to starter", (c / c[0]).round(3))

out = {}
for m in [int(x) for x in (sys.argv[1] if len(sys.argv) > 1 else "0,3,10,30,100").split(",")]:
    best = None
    for seed, start in enumerate((np.load(guard.WORK / "tree-pow-pooled.npy"), trees.starter(), np.load(guard.WORK / "tree-pow-seed5.npy"))):
        u, s = np.concatenate([u2] + [v1] * m), np.concatenate([s2] + [s1] * m)
        e, _ = tree_search.search(u, s, sat=-POW, floor=1e-9, start=start, kicks=5, seed=seed)
        c = two(e) + m * float(price(H1(e)).sum())
        if best is None or c < best[1]:
            best = (e, c)
    e = best[0]
    np.save(guard.WORK / f"tree-joint{m}.npy", e)
    out[m] = dict(two=(two(e) / base2) ** 0.5, one=(float(price(H1(e)).sum()) / base1) ** 0.5)
    print(f"m {m:4d}: two-body ratio {out[m]['two']:.4f}  one-body ratio {out[m]['one']:.4f}", flush=True)
json.dump(out, open(guard.WORK / "tree_joint.json", "w"), indent=1)
