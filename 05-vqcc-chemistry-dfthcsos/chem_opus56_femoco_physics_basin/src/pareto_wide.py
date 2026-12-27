# SPDX-License-Identifier: Apache-2.0
"""Beyond the requested grid: R = 1..48, B = 31..127, C = 8..60 at brot 6 and 7 (exact official calls),
and the best shapes under the fitted error model for several gates."""
import guard
import sweep
import pareto as p

import csv
import math
import time

import numpy as np

RS, BS, CS = range(1, 49), range(31, 128), range(8, 61)
t0 = time.time()
path = guard.WORK / "sweep_wide.npz"
if path.exists():
    G = np.load(path)["grid"].astype(np.int64)
else:
    G = np.full((2, len(RS), len(BS), len(CS), 6), -1, np.int64)
    for ib, b in enumerate((6, 7)):
        for i, R in enumerate(RS):
            for j, B in enumerate(BS):
                if 76 + R * B > 4096:
                    continue
                for k, C in enumerate(CS):
                    r = sweep.raw(R, B, C, b)
                    if r is not None:
                        G[ib, i, j, k] = r
        print("brot", b, f"{time.time() - t0:.0f}s", flush=True)
    np.savez_compressed(path, grid=G.astype(np.int32))
R, B, C = np.meshgrid(RS, BS, CS, indexing="ij")
A = 76 + R * B
sel = np.ceil(np.log2(A)).astype(int)
floor, _ = p.fit_floor()
rounding = p.fit_rounding()
cont = floor(R, B, C)
rows = []
for ib, b in enumerate((6, 7)):
    g = G[ib]
    T = g[..., 0] + g[..., 1] + g[..., 2]
    part = rounding(R * B) * 2.0 ** (7 - b)
    err, late = np.sqrt(cont**2 + part**2), np.sqrt(cont**2 + (p.LONG * part) ** 2)
    for J in (5, 6, 7, 8, 10):
        Q = g[..., 3] + J * b + np.maximum(np.maximum(g[..., 4], g[..., 5]), np.maximum(0, 128 - sel - J * b))
        load = math.ceil(75 / J) * p.bound(A, J * b)
        for eta in (1.2, 1.5):
            S = p.LAM * Q * (T + 2 * eta * load) / 1e6
            for gate, lim in (("continuous <= 17", cont <= 17), ("rounded <= 20, short pass", err <= 20), ("rounded <= 20, two passes", late <= 20)):
                m = np.where(lim & (g[..., 0] >= 0), S, np.inf)
                i = np.unravel_index(np.argmin(m), m.shape)
                if np.isfinite(m[i]):
                    rows.append(dict(gate=gate, eta=eta, brot=b, J=J, R=int(R[i]), B=int(B[i]), C=int(C[i]), A=int(A[i]), Q=int(Q[i]), T_heur=int(T[i]), loader=float(eta * load[i]),
                                     score_M=float(S[i]), continuous=float(cont[i]), rounded=float(err[i]), rounded_long=float(late[i])))
with open(guard.WORK / "pareto_wide.csv", "w", newline="") as h:
    o = csv.DictWriter(h, rows[0].keys())
    o.writeheader()
    o.writerows(rows)
for r in sorted(rows, key=lambda r: (r["gate"], r["eta"], r["score_M"])):
    print({k: (round(v, 1) if isinstance(v, float) else v) for k, v in r.items()})
print("\nB = 63 and B = 127 at equal row count, brot 7, J 5:")
for (r, bb, c) in [(12, 127, 36), (24, 63, 33), (24, 63, 28), (24, 63, 25), (28, 63, 28), (30, 63, 24), (31, 63, 22), (15, 127, 28), (11, 127, 37), (22, 63, 33), (20, 63, 37), (18, 63, 40), (36, 47, 30), (32, 47, 32), (40, 40, 28)]:
    i = (r - 1, bb - 31, c - 8)
    g = G[1][i]
    q = int(g[3] + 35 + max(g[4], g[5], 128 - sel[i] - 35))
    t = int(g[0] + g[1] + g[2])
    print((r, bb, c), "A", int(A[i]), "Q", q, "T_heur", t, "Q*T_heur/405/6422", round(q * t / 405 / 6422, 3), "model cont", round(float(cont[i]), 2), "budget/pass for 200M", round((200e6 / (46.786180 * q) - t) / 2), "bound*15", round(float(15 * p.bound(np.array(76.0 + r * bb), 35))))
