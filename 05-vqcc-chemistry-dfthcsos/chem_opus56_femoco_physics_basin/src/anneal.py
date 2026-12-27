# SPDX-License-Identifier: Apache-2.0
"""Gauss-Newton grid homotopy: all angles are pulled to the grid together, stiff ones first.

Merit = error_2^2 + sum_i h_i dist(theta_i, grid)^2 with h_i = H_ii * c * (H_ii / tau)^p.
tau falls geometrically, so an angle locks once h_i passes its compensated curvature.
Each stage is one damped Gauss-Newton step on angles and weights (preconditioned CG).
"""
import femoco as f
import gn
import guard
import trees

import json
import sys
import time

import numpy as np

F4 = np.float32


class Homotopy:
    def __init__(self, ref, theta, w, edges, brot, log=print):
        self.prob = gn.Problem(ref, edges)
        self.step, self.brot, self.edges = 2 * np.pi / 2**brot, brot, np.asarray(edges)
        self.theta, self.w = np.array(theta, float), np.array(w, float)
        self.frozen = np.zeros(self.theta.shape, bool)
        self.log, self.t0, self.cg, self.cuts, self.damp = log, time.time(), 0, 0, 1e-7
        self.linearize()

    def linearize(self):
        self.val, (self.gt, self.gw) = self.prob.value(self.theta, self.w, grad=True)
        self.diag = self.prob.diagonal()[0].astype(float)

    def snap(self, th):
        return np.rint(th / self.step) * self.step

    def offset(self, th):
        return th - self.snap(th)

    def merit(self, th, w, h):
        return self.prob.value(th, w)[0] + float(np.sum(h * self.offset(th) ** 2))

    def stage(self, h, itmax, tol=0.1, tries=5):
        """One Gauss-Newton step with grid stiffness h on the angles that are still free.

        `damp` is a constant angle-space damping: it limits how far soft angles travel, which
        is what keeps the pulled and frozen angles above them where the linear model puts them.
        """
        off = self.offset(self.theta)
        before = self.val + float(np.sum(h * off**2))
        wfac = self.prob.weight_factors()
        mw = 1e-7 * float(np.mean([4 * e1.mean() * e2.mean() for e1, _, e2, _ in wfac]))
        rt = -(self.gt + h * off)
        for _ in range(tries):
            add = h + self.damp + 1e-6 * self.diag
            xt, xw, k = gn.pcg(self.prob, rt, -self.gw, ~self.frozen, self.diag, wfac, add, mw, tol, itmax)
            self.cg += k + 1
            at, aw = self.prob.curvature(xt, xw)
            model = 2 * float(np.sum(rt * xt) - np.sum(self.gw * xw)) - float(np.sum(at * xt) + np.sum(aw * xw) + np.sum(h * xt * xt))
            th = gn.retract(self.theta, xt, self.edges, self.frozen)
            w = self.w + xw
            gain = (before - self.merit(th, w, h)) / max(model, 1e-30)
            if gain > 0:
                self.theta, self.w = th, w
                self.linearize()
                self.damp *= 0.5 if gain > 0.8 else 1.0 if gain > 0.5 else 2.5
                self.damp = float(np.clip(self.damp, 1e-9, 1e-2))
                return True
            self.damp = min(self.damp * 8.0, 1e-2)
            self.cuts += 1
        return False
    def lock(self, h, ratio, within):
        """Put strongly pulled angles exactly on the grid and take them out of the solve."""
        new = ~self.frozen & (h > ratio * self.diag) & (abs(self.offset(self.theta)) < within * self.step)
        if new.any():
            # Work in the canonical gauge used by the retraction.
            u = gn.kern.frames(self.theta, self.edges, False)[0]
            th = f.angles_of(u, self.edges)
            self.theta = np.where(new | self.frozen, self.snap(th), th)
            self.frozen |= new
            self.linearize()
        return int(new.sum())

    def run(self, stages, itmax, c=0.02, p=1.5, tau0=2.0, knee=1e-2, tau1=1e-6, early=0.55, cap=8.0, every=20, ratio=0.5, within=0.05):
        n = int(stages * early)  # stages spent on the stiffest angles
        taus = np.r_[np.geomspace(tau0, knee, n, endpoint=False), np.geomspace(knee, tau1, stages - n)]
        every = int(every)
        for k, tau in enumerate(taus):
            h = self.diag * np.minimum(cap, c * (self.diag / tau) ** p)
            self.stage(h, itmax)
            self.lock(self.diag * np.minimum(cap, c * (self.diag / tau) ** p), ratio, within)
            if k % every == every - 1 or k == stages - 1:
                snapped = self.prob.value(self.snap(self.theta), self.w)[0] ** 0.5
                self.log(f"  {k + 1:4d}/{stages} tau {tau:.1e} e2 {1e3 * self.val**0.5:8.3f} snapped {1e3 * snapped:8.3f} mHa  frozen {self.frozen.mean():.3f} cg {self.cg} cut {self.cuts} damp {self.damp:.0e} [{time.time() - self.t0:.0f}s]")
        return self
    def finish(self):
        """Exact integer words and the weight-only optimum on them."""
        self.theta = np.rint(self.theta / self.step) * self.step
        _, self.w, e, _ = gn.solve(self.prob, self.theta, self.w, free=np.zeros(self.theta.shape, bool), outer=12, itmax=80, tol=0.01, mu=1e-8, stop=1e-5)
        self.linearize()
        return e

    def words(self):
        return np.rint(self.theta / self.step).astype(np.int64) % (1 << self.brot)


def start(name, tree):
    """Continuous solution re-encoded on another tree."""
    z = np.load(guard.WORK / f"cont-{name}.npz")
    u = gn.kern.frames(z["theta"], z["edges"], False)[0]
    if tree == "own":
        return z["theta"], z["w"], z["edges"], u
    if tree.startswith(("rate", "sat", "mix", "pow")):
        e = np.load(guard.WORK / f"tree-{tree}.npy")
    else:
        uu, s, _ = trees.rows_of(name)
        e = trees.family(uu, s)[tree]
    return f.angles_of(u, e), z["w"], e, u


if __name__ == "__main__":
    name, tree, brot, stages, itmax = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
    kw = {k: float(v) for k, v in (a.split("=") for a in sys.argv[6:])}
    ref = f.Ref()
    th, w, e, _ = start(name, tree)
    H = Homotopy(ref, th, w, e, brot, log=lambda s: print(s, flush=True))
    cont = H.val**0.5
    H.run(stages, itmax, **kw)
    e2 = H.finish()
    q = float(np.sqrt(max(0, e2**2 - cont**2)))
    row = dict(solution=name, tree=tree, brot=brot, stages=stages, itmax=itmax, **kw, continuous=cont, e2=e2, quantization_part=q, cg=H.cg, seconds=time.time() - H.t0)
    print("RESULT", {k: (round(1e3 * v, 3) if k in ("continuous", "e2", "quantization_part") else v) for k, v in row.items()}, "peak GiB", round(guard.peak_gib(), 2), flush=True)
    with open(guard.WORK / "anneal.jsonl", "a") as o:
        o.write(json.dumps(row) + "\n")
    np.savez(guard.WORK / f"q-{name}-{tree}-b{brot}-{stages}.npz", words=H.words(), w=H.w, edges=H.edges, brot=brot, e2=e2)
