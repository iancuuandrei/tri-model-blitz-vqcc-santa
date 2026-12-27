# SPDX-License-Identifier: Apache-2.0
"""One tree for every shape: power-law tree searches on single fits and on all cold fits pooled.

Prints sqrt(price(tree) / price(starter)) = ratio of forecast quantization parts, fit by fit, and
saves the tree with the best mean ratio as work/tree-default.npy.
"""
import femoco as f
import guard
import trees
import tree_search

import csv

import numpy as np

H0, POW = 2.6e-8, 0.615
price = lambda H: H / (1.0 + (H / H0) ** (1.0 - POW))
FITS = ["9_127_45", "9_127_40", "10_127_41", "11_127_37", "12_127_36", "13_127_33", "15_127_28", "9_105_45", "12_79_35", "15_63_28"]

fits = {}
for name in FITS:
    z = np.load(guard.WORK / f"fit-{name}.npz")
    fits[name] = (z["u"], z["s"])
uu, ss, _ = trees.rows_of("cold43")
fits["cold43"] = (uu, ss)


def cost(name, e):
    u, s = fits[name]
    return float(price(f.amplitudes(u, e) ** 2 * 4 * s[:, None] ** 2).sum())


base = {n: cost(n, trees.starter()) for n in fits}
seed_tree = np.load(guard.WORK / "tree-sat1e-04-cold43.npy")
cand = {"starter": trees.starter(), "sat1e-04-cold43": seed_tree}
pool = ["9_127_45", "10_127_41", "11_127_37", "12_127_36"]
u = np.concatenate([fits[n][0] for n in pool])
s = np.concatenate([fits[n][1] for n in pool])
for tag, (a, b) in {"pooled": (u, s), **{n: fits[n] for n in ("9_127_45", "11_127_37", "15_127_28")}}.items():
    best = None
    for seed, st in enumerate((seed_tree, trees.starter())):
        e, _ = tree_search.search(a, b, sat=-POW, floor=1e-9, start=st, kicks=6, seed=seed)
        c = float(price(f.amplitudes(a, e) ** 2 * 4 * b[:, None] ** 2).sum())
        if best is None or c < best[1]:
            best = (e, c)
    cand[f"power-{tag}"] = best[0]
    np.save(guard.WORK / f"tree-pow-{tag}.npy", best[0])
rows = []
for tag, e in cand.items():
    r = {n: (cost(n, e) / base[n]) ** 0.5 for n in fits}
    rows.append(dict(tree=tag, mean=float(np.mean(list(r.values()))), **r))
    print(f"{tag:18s} mean {rows[-1]['mean']:.4f} | " + " ".join(f"{n} {v:.4f}" for n, v in r.items()), flush=True)
with open(guard.WORK / "tree_transfer.csv", "w", newline="") as h:
    o = csv.DictWriter(h, rows[0].keys())
    o.writeheader()
    o.writerows(rows)
best = min(rows, key=lambda r: r["mean"])["tree"]
np.save(guard.WORK / "tree-default.npy", cand[best])
print("default tree:", best)
print(np.asarray(cand[best]).tolist())
