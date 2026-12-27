# SPDX-License-Identifier: Apache-2.0
"""Continuous optimum in the basin of each table: splits error_2 into capacity and quantization."""
import femoco as f
import gn
import guard

import json
import sys
import time

import numpy as np

OUT = guard.WORK / "relax.json"


def load_any(name):
    """(theta, w, edges, words or None, brot) for a quantized table or a sibling V/W continuous file."""
    if name in f.TABLES:
        t = f.load_table(f.TABLES[name])
        return f.angles_of(t["u"].reshape(-1, f.N), t["edges"]), t["w"], t["edges"], t["words"][f.N :], t["brot"]
    path = f.SIB / "chem_astra_wave10_cold_brot7_admm" / "work" / f"{name}.npz"
    z = np.load(path)
    edges = np.load(f.TABLES["cold43"])["tree_edges"]
    return f.angles_of(f.unit(z["V"].astype(float)).reshape(-1, f.N), edges), z["W"].astype(float), edges, None, 7


if __name__ == "__main__":
    ref = f.Ref()
    done = json.loads(OUT.read_text()) if OUT.exists() else {}
    for name in sys.argv[1:]:
        theta, w, edges, words, brot = load_any(name)
        prob = gn.Problem(ref, edges)
        t0 = time.time()
        # Weights only first: the error of the words themselves.
        frozen = np.zeros(theta.shape, bool)
        _, w1, ew, _ = gn.solve(prob, theta, w, free=frozen, outer=12, itmax=80, tol=0.01, mu=1e-8, stop=1e-5)
        start = prob.value(theta, w)[0] ** 0.5
        print(name, w.shape, "e2 as stored", round(1e3 * start, 4), "weights refitted", round(1e3 * ew, 4), flush=True)
        th, wc, ec, hist = gn.solve(prob, theta, w1, outer=40, itmax=60, tol=0.03, mu=1e-6, stop=2e-3, log=lambda s: print(s, flush=True), budget=400)
        step = 2 * np.pi / 2**brot
        moved = np.abs((th - theta + np.pi) % (2 * np.pi) - np.pi) / step
        amp = f.amplitudes(kern_u := gn.kern.frames(th, edges, False)[0], edges)
        live = amp > 0.05
        row = dict(shape=list(w.shape), brot=brot, e2_stored=start, e2_weight_refit=ew, e2_continuous=ec,
                   quantization_part=float(np.sqrt(max(0, start**2 - ec**2))), seconds=time.time() - t0,
                   median_move_in_steps=float(np.median(moved[live])), history=hist)
        done[name] = row
        OUT.write_text(json.dumps(done, indent=2))
        np.savez(guard.WORK / f"cont-{name}.npz", theta=th, w=wc, edges=edges, e2=ec)
        print(name, {k: (round(1e3 * v, 3) if k.startswith("e2") or k == "quantization_part" else v) for k, v in row.items() if k != "history"}, "peak GiB", round(guard.peak_gib(), 2), flush=True)
