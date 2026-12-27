# SPDX-License-Identifier: Apache-2.0
"""Per-angle travel limits: does an individual damping make long CG solves usable after locking?

Usage: travel.py <solution> <tree> <count> <seconds> <itmax> <limit rad> [mode]
"""
import femoco as f
import gn
import guard
import anneal
import progressive

import json
import sys
import time

import numpy as np


class Travel(progressive.Progressive):
    """Damping d_k per angle. After a solve, angles that moved more than `limit` get a larger d_k."""

    limit = 0.3

    def reset(self):
        self.own = np.full(self.theta.shape, 1e-9)

    def stage2(self, itmax, tol=0.03, tries=8):
        wfac = self.prob.weight_factors()
        mw = 1e-7 * float(np.mean([4 * e1.mean() * e2.mean() for e1, _, e2, _ in wfac]))
        for t in range(tries):
            add = self.own + self.damp + 1e-6 * self.diag
            xt, xw, k = gn.pcg(self.prob, -self.gt, -self.gw, ~self.frozen, self.diag, wfac, add, mw, tol, itmax)
            self.cg += k + 1
            far = abs(xt) / self.limit
            big = far > 1
            # Predicted decrease is evaluated for the clipped step actually taken.
            x = np.clip(xt, -self.limit, self.limit)
            at, aw = self.prob.curvature(x, xw)
            model = -2 * float(np.sum(self.gt * x) + np.sum(self.gw * xw)) - float(np.sum(at * x) + np.sum(aw * xw))
            th = gn.retract(self.theta, x, self.edges, self.frozen)
            w = self.w + xw
            new = self.prob.value(th, w)[0]
            gain = (self.val - new) / max(model, 1e-30)
            self.own = np.where(big, np.maximum(self.own, 1e-10) * np.minimum(far, 8.0) ** 1.5, np.where(far < 0.3, self.own * 0.6, self.own)).clip(1e-12, 1.0)
            self.info = dict(big=int(big.sum()), gain=gain, tries=t + 1, k=k)
            if model > 0 and gain > 0:
                self.theta, self.w = th, w
                self.linearize()
                self.damp = float(np.clip(self.damp * (0.4 if gain > 0.7 else 1.0 if gain > 0.35 else 3.0), 1e-12, 1e-2))
                return True
            self.damp = max(self.damp * 8.0, 1e-9)
        return False


if __name__ == "__main__":
    name, tree, count, seconds, itmax = sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4]), int(sys.argv[5])
    th, w, e, _ = anneal.start(name, tree)
    P = Travel(f.Ref(), th, w, e, 7)
    P.limit = float(sys.argv[6])
    P.reset()
    base = P.val
    P.freeze(count)
    hist, t0, k = [(0, 1e3 * P.val**0.5)], time.time(), 0
    while time.time() - t0 < seconds:
        k += 1
        if not P.stage2(60 if k <= 6 else itmax, 0.03 if k <= 6 else 0.01):
            print("rejected", P.info)
            break
        hist.append((P.cg, 1e3 * P.val**0.5))
        print(f"step {k:3d} e2 {hist[-1][1]:8.4f} mHa  price {(P.val - base) / count / (P.step**2 / 12):.2e}  damp {P.damp:.0e} own>1e-7 {float((P.own > 1e-7).mean()):.3f} {P.info} cg {P.cg} {time.time() - t0:.0f}s", flush=True)
    json.dump(dict(solution=name, tree=tree, count=count, itmax=itmax, limit=P.limit, history=hist), open(guard.WORK / f"travel-{name}-{count}-{itmax}-{P.limit:g}.json", "w"))
