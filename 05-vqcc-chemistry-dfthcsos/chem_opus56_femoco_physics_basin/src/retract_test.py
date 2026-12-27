# SPDX-License-Identifier: Apache-2.0
"""Convergence of the vector-space retraction against the recorded angle-space run."""
import json, sys
import femoco as f, gn, guard, relax
import numpy as np

name, itmax, mu = sys.argv[1], int(sys.argv[2]), float(sys.argv[3])
ref = f.Ref()
theta, w, edges, _, _ = relax.load_any(name)
prob = gn.Problem(ref, edges)
old = json.loads(relax.OUT.read_text())[name]["history"]
th, w, e, hist = gn.solve(prob, theta, w, outer=int(sys.argv[4]), itmax=itmax, tol=0.03, mu=mu, stop=5e-4, log=lambda s: print(s, flush=True))
print("angle-space history ", [round(1e3 * x, 2) for x in old[::4]])
print("vector-space history", [round(1e3 * x, 2) for x in hist[::4]])
np.savez(guard.WORK / f"cont-{name}.npz", theta=th, w=w, edges=edges, e2=e)
