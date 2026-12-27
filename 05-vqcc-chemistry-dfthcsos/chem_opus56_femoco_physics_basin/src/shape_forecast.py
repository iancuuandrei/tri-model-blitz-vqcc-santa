# SPDX-License-Identifier: Apache-2.0
"""Post-quantization forecast for every cold continuous fit on disk, on the starter tree and on
trees searched for each fit. Price law: price(H) = c H^p, capped at H (power_fit.py)."""
import femoco as f
import gn
import guard
import trees
import tree_search

import csv
import sys
from pathlib import Path

import numpy as np

W48 = guard.ROOT.parent / "chem_astra_wave12_allgreen_b7_sub220m" / "work"
C, POW = 1.21e-3, 0.615
SHAPES = ["9_127_45", "9_127_40", "10_127_41", "11_127_37", "12_127_36", "13_127_33", "15_127_28", "9_105_45", "10_94_42", "12_79_35", "13_72_32", "14_67_30", "15_63_30", "15_63_28"]
ref = f.Ref()
rows = []
for name in SHAPES:
    z = np.load(W48 / f"s{name}d1.npz")
    u, w = f.unit(z["V"]).reshape(-1, f.N), z["W"]
    prob = gn.Problem(ref, trees.starter())
    val, _ = prob.value(f.angles_of(u, trees.starter()), w, grad=True)
    s = prob.diagonal()[1].astype(float)
    np.savez(guard.WORK / f"fit-{name}.npz", u=u, w=w, s=s, e2=val**0.5)
    stiff = lambda e: f.amplitudes(u, e) ** 2 * 4 * s[:, None] ** 2
    best = None
    for seed, start in enumerate((trees.starter(), np.load(guard.WORK / "tree-sat1e-04-cold43.npy"))):
        e, c = tree_search.search(u, s, sat=1e-4, start=start, kicks=8, seed=seed)
        if best is None or c < best[1]:
            best = (e, c)
    np.save(guard.WORK / f"tree-sat-{name}.npy", best[0])
    cont = 1e3 * val**0.5
    row = dict(shape=name.replace("_", ","), A=76 + len(u), continuous=cont)
    for tag, e in (("starter", trees.starter()), ("searched", best[0])):
        H = stiff(e)
        price = np.minimum(C * H**POW, H).sum()
        for b in (7, 6):
            q = 1e3 * ((2 * np.pi / 2**b) ** 2 / 12 * price) ** 0.5
            row[f"{tag}_b{b}_quant"] = q
            row[f"{tag}_b{b}_e2"] = (cont**2 + q**2) ** 0.5
    rows.append(row)
    print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
with open(guard.WORK / "shape_forecast.csv", "w", newline="") as h:
    o = csv.DictWriter(h, rows[0].keys())
    o.writeheader()
    o.writerows(rows)
