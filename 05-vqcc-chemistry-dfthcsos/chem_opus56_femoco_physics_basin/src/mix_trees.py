# SPDX-License-Identifier: Apache-2.0
"""Mixed-cost trees: log mass plus a linear charge on stiff angles."""
import sys, time
import numpy as np
import femoco as f, guard, trees, tree_search

name = sys.argv[1]
u, s, _ = trees.rows_of(name)
ref = trees.costs(u, s, trees.starter())
old = np.load(guard.WORK / f"tree-rate-{name}.npy")
t0 = time.time()
e, c = tree_search.search(u, s, 0.0, start=old)
print("check against the NumPy search: old", trees.costs(u, s, old)["log"], "C++ from it", trees.costs(u, s, e)["log"], f"{time.time() - t0:.1f}s")
for lin in (0.0, 100.0, 300.0, 1000.0, 3000.0, 10000.0):
    t0 = time.time()
    best = None
    for seed, start in enumerate((trees.starter(), old, np.load(f.TABLES["guarded"])["tree_edges"])):
        e, c = tree_search.search(u, s, lin, start=start, kicks=12, seed=seed)
        if best is None or c < best[1]:
            best = (e, c)
    r = trees.costs(u, s, best[0])
    H = f.amplitudes(u, best[0]) ** 2 * 4 * s[:, None] ** 2
    top = np.sort(H.ravel())[::-1]
    np.save(guard.WORK / f"tree-mix{int(lin)}-{name}.npy", best[0])
    print(f"lin {lin:7.0f}  mean log2 {r['log']:.3f}  ideal ratio {2 ** ((r['log'] - ref['log']) / 2):.3f}  naive ratio {(r['naive'] / ref['naive']) ** 0.5:.4f}  depth {r['depth']:.3f}  top-1024 sum {top[:1024].sum():.1f}  [{time.time() - t0:.0f}s]", flush=True)
