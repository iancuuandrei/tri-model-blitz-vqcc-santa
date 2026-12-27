# SPDX-License-Identifier: Apache-2.0
"""How close does the error model come to 20 mHa among all grid points whose model score is below a target?

Two grids: the requested one (R <= 24, brot 5-8) and the wide one (R <= 48, B <= 127, C 8-60, brot 6 and 7).
The score uses loaders at 1.0, 1.2 and 1.5 times the counting bound; the rounding part is at two-pass effort.
"""
import guard
import pareto as p

import json
import math

import numpy as np

floor, _ = p.fit_floor()
rounding = p.fit_rounding()


def grids():
    yield "requested", p.Rg, p.Bg, p.Cg, {b: p.G[i] for i, b in enumerate(p.BROT)}
    g = np.load(guard.WORK / "sweep_wide.npz")["grid"]
    R, B, C = np.meshgrid(range(1, 49), range(31, 128), range(8, 61), indexing="ij")
    yield "wide", R, B, C, {6: g[0], 7: g[1]}


rows = []
for grid, R, B, C, G in grids():
    A = 76 + R * B
    sel = np.ceil(np.log2(A)).astype(int)
    cont, part7 = floor(R, B, C), p.LONG * rounding(R * B)
    for b, g in G.items():
        g = g.astype(np.int64)
        ok, T = g[..., 0] >= 0, g[..., 0] + g[..., 1] + g[..., 2]
        err = np.sqrt(cont**2 + (part7 * 2.0 ** (7 - b)) ** 2)
        for target in (200, 220, 240, 260, 280, 300):
            for eta in (1.0, 1.2, 1.5):
                best = None
                for J in range(4, 11):
                    Q = g[..., 3] + J * b + np.maximum(np.maximum(g[..., 4], g[..., 5]), np.maximum(0, 128 - sel - J * b))
                    load = eta * math.ceil(75 / J) * p.bound(A, J * b)
                    S = p.LAM * Q * (T + 2 * load) / 1e6
                    m = np.where(ok & (S < target), err, np.inf)
                    i = np.unravel_index(np.argmin(m), m.shape)
                    if np.isfinite(m[i]) and (best is None or m[i] < best["error_mHa"]):
                        best = dict(grid=grid, target_M=target, loader_over_bound=eta, brot=b, J=J, R=int(R[i]), B=int(B[i]), C=int(C[i]), Q=int(Q[i]), T_heur=int(T[i]),
                                    loader_ccx=round(float(load[i])), score_M=round(float(S[i]), 1), continuous_mHa=round(float(cont[i]), 2), error_mHa=round(float(m[i]), 2))
                if best:
                    rows.append(best)
(guard.WORK / "below200.json").write_text(json.dumps(rows, indent=1))
for t in (200, 220, 240):
    for eta in (1.0, 1.2, 1.5):
        for grid in ("requested", "wide"):
            r = min((r for r in rows if r["target_M"] == t and r["loader_over_bound"] == eta and r["grid"] == grid), key=lambda r: r["error_mHa"])
            print(t, eta, grid, f"({r['R']},{r['B']},{r['C']}) brot {r['brot']} J {r['J']} Q {r['Q']} T {r['T_heur']} loader {r['loader_ccx']} score {r['score_M']} continuous {r['continuous_mHa']} total {r['error_mHa']}")
