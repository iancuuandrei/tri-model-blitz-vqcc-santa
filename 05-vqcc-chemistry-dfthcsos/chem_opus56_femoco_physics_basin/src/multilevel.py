# SPDX-License-Identifier: Apache-2.0
"""Multilevel compensated lattice descent for grid-valued Givens angles.

Angles are frozen on the grid from stiff to soft. While softer angles and all weights are
still continuous, a one-step flip of a frozen angle i changes the relaxed error by
    2 g_i D + S_ii D^2,   S = H_AA - H_AF H_FF^-1 H_FA,
so flips are priced with the Schur curvature S, not with the raw curvature H_ii that an
isolated coordinate move would see. S_ii is estimated by random probing.
"""
import femoco as f
import gn
import guard

import json
import sys
import time

import numpy as np

F4 = np.float32


class Descent:
    def __init__(self, ref, theta, w, edges, brot, seed=0, log=print):
        self.prob = gn.Problem(ref, edges)
        self.step = 2 * np.pi / 2**brot
        self.brot, self.edges = brot, edges
        self.theta, self.w = np.array(theta, float), np.array(w, float)
        self.frozen = np.zeros(self.theta.shape, bool)
        self.rng = np.random.default_rng(seed)
        self.log, self.t0 = log, time.time()
        self.cg = 0
        self.refresh()

    def refresh(self):
        val, (self.gt, self.gw) = self.prob.value(self.theta, self.w, grad=True)
        self.val = val
        self.diag, self.s, self.a = self.prob.diagonal()
        return val

    def relax(self, outer=2, itmax=40, tol=0.05, stop=3e-3):
        """Re-optimize every free angle and all weights."""
        th, w, e, _ = gn.solve(self.prob, self.theta, self.w, free=~self.frozen, outer=outer, itmax=itmax, tol=tol, mu=1e-7, stop=stop)
        self.theta, self.w = th, w
        return self.refresh()

    def schur_ratio(self, probes=3, itmax=40):
        """Ratio S_ii / H_ii, pooled in stiffness deciles, from random sign probes."""
        p = self.prob
        wfac = p.weight_factors()
        mw = 1e-7 * float(np.mean([4 * e1.mean() * e2.mean() for e1, _, e2, _ in wfac]))
        mt = 1e-7 * float(self.diag.mean())
        z0 = np.zeros(self.w.shape, F4)
        idx = np.flatnonzero(self.frozen.ravel())
        order = idx[np.argsort(-self.diag.ravel()[idx])]
        parts = np.array_split(order, min(10, max(1, len(order) // 50)))
        num, den = np.zeros(len(parts)), np.array([self.diag.ravel()[q].sum() for q in parts])
        for _ in range(probes):
            z = np.where(self.frozen, self.rng.choice([-1.0, 1.0], self.frozen.shape), 0.0).astype(F4)
            ht, hw = p.curvature(z, z0)
            xt, xw, _ = gn.pcg(p, -ht, -hw, ~self.frozen, self.diag, wfac, mt, mw, 0.03, itmax)
            st, _ = p.curvature(z + xt, xw)
            zs = (z * st).ravel()
            num += [zs[q].sum() for q in parts]
        ratio = np.clip(num / probes / den, 1e-6, 1.5)
        out = np.ones(self.frozen.size)
        for q, r in zip(parts, ratio):
            out[q] = r
        return out.reshape(self.frozen.shape), ratio

    def flips(self, ratio, share, safety=1.0):
        """Apply the most profitable compensated one-step flips. Returns the number kept."""
        S = np.maximum(self.diag * ratio, 1e-14)
        gain = np.where(self.frozen, 2 * abs(self.gt) * self.step - safety * S * self.step**2, -1.0).ravel()
        good = np.flatnonzero(gain > 1e-12)
        if not len(good):
            return 0, 0
        good = good[np.argsort(-gain[good])]
        n = max(1, int(np.ceil(share * len(good))))
        save = (self.theta.copy(), self.w.copy(), self.val)
        while n:
            pick = good[:n]
            th = self.theta.ravel().copy()
            th[pick] -= np.sign(self.gt.ravel()[pick]) * self.step
            self.theta = th.reshape(self.theta.shape)
            self.refresh()
            new = self.relax(outer=2, itmax=30, tol=0.08, stop=0.02)
            if new < save[2]:
                return n, len(good)
            self.theta, self.w = save[0].copy(), save[1].copy()
            self.refresh()
            n //= 3
        return 0, len(good)

    def freeze(self, count):
        """Round the `count` stiffest free angles to the nearest grid value."""
        d = np.where(self.frozen, -1.0, self.diag).ravel()
        pick = np.argpartition(-d, min(count, d.size - 1))[:count]
        pick = pick[d[pick] >= 0]
        th = self.theta.ravel()
        th[pick] = np.rint(th[pick] / self.step) * self.step
        fr = self.frozen.ravel()
        fr[pick] = True
        self.refresh()
        return len(pick)

    def report(self, tag, **kw):
        extra = " ".join(f"{k} {v}" for k, v in kw.items())
        self.log(f"{tag:10s} frozen {int(self.frozen.sum()):6d} e2 {1e3 * self.val**0.5:8.3f} mHa {extra} [{time.time() - self.t0:.0f}s]")

    def run(self, sizes, rounds, share=0.3, min_gain=2e-3):
        """One downward sweep through the levels."""
        for n in sizes:
            self.freeze(n)
            raw = self.val**0.5
            self.relax(outer=3, itmax=50, tol=0.03)
            first = self.val**0.5
            ratio, pooled = self.schur_ratio()
            kept = tried = 0
            for k in range(rounds):
                before = self.val
                kept, tried = self.flips(ratio, share)
                if not kept or 1 - self.val / before < min_gain:
                    break
            self.report("level", rounded=round(1e3 * raw, 2), relaxed=round(1e3 * first, 2), rounds=k + 1, left=tried,
                        ratio=f"{pooled[0]:.3f}..{pooled[-1]:.3f}")
        return self.val**0.5

    def words(self):
        q = np.rint(self.theta / self.step).astype(np.int64)
        return q % (1 << self.brot)


def levels(n, first=512, growth=1.6):
    out = []
    size = first
    while sum(out) < n:
        out.append(min(int(size), n - sum(out)))
        size *= growth
    return out


if __name__ == "__main__":
    name, tag = sys.argv[1], sys.argv[2]
    rounds = int(sys.argv[3]) if len(sys.argv) > 3 else 12
    first = int(sys.argv[4]) if len(sys.argv) > 4 else 512
    growth = float(sys.argv[5]) if len(sys.argv) > 5 else 1.6
    ref = f.Ref()
    z = np.load(guard.WORK / f"cont-{name}.npz")
    d = Descent(ref, z["theta"], z["w"], z["edges"], 7, log=lambda s: print(s, flush=True))
    d.report("start")
    d.run(levels(d.theta.size, first, growth), rounds)
    # Final weight-only solve on exact grid words.
    q = d.words()
    th = q * d.step
    _, w, e, _ = gn.solve(d.prob, th, d.w, free=np.zeros(th.shape, bool), outer=10, itmax=80, tol=0.01, mu=1e-8, stop=1e-5)
    print(tag, "final e2 on integer words", round(1e3 * e, 4), "mHa", f"{time.time() - d.t0:.0f}s", "peak GiB", round(guard.peak_gib(), 2), flush=True)
    np.savez(guard.WORK / f"ml-{tag}.npz", words=q, w=w, edges=z["edges"], brot=7, e2=e)
