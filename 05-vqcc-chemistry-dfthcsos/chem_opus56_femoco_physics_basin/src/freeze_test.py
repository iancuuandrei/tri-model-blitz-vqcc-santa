# SPDX-License-Identifier: Apache-2.0
"""Lock the stiffest angles at once, then let everything else re-optimize for a long time."""
import femoco as f, gn, guard, anneal
import sys, time
import numpy as np

name, tree, count, outer, itmax = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
ref = f.Ref()
th, w, e, _ = anneal.start(name, tree)
prob = gn.Problem(ref, e)
cont = prob.value(th, w, grad=True)[0] ** 0.5
H = prob.diagonal()[0]
step = 2 * np.pi / 128
pick = np.argpartition(-H.ravel(), count)[:count]
frozen = np.zeros(H.size, bool)
frozen[pick] = True
frozen = frozen.reshape(H.shape)
th = np.where(frozen, np.rint(th / step) * step, th)
print(f"{name} {tree}: continuous {1e3 * cont:.3f}, {count} stiffest angles rounded: {1e3 * prob.value(th, w)[0] ** 0.5:.2f} mHa", flush=True)
t0 = time.time()
th2, w2, err, hist = gn.solve(prob, th, w, free=~frozen, outer=outer, itmax=itmax, tol=0.03, mu=1e-3, stop=2e-4, log=lambda s: print(s, flush=True) if int(s.split()[1]) % 6 == 0 else None)
assert np.allclose(np.rint(th2[frozen] / step), th2[frozen] / step, atol=1e-6)
print(f"after {len(hist) - 1} steps: {1e3 * err:.3f} mHa in {time.time() - t0:.0f}s")
np.savez(guard.WORK / f"freeze-{name}-{tree}-{count}.npz", theta=th2, w=w2, edges=e, frozen=frozen, e2=err)
