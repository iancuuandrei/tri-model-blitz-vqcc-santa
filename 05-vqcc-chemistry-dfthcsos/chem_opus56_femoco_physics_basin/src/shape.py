# SPDX-License-Identifier: Apache-2.0
"""Shaping: minimize the squared error plus the predicted rounding error on a given tree.

  V = ||Y'Y - M||^2 + noise * sum_(b, k) phi(H_bk),   H = 4 a^2 s^2,  phi(H) = H / (1 + H / knee)

Usage: shape.py <solution> <tree> <tag> [noise=1 knee=1e-4 steps=60 itmax=60 brot=7]
noise is in units of step^2 / 12. Writes work/cont-<tag>.npz (theta, w, edges).
"""
import femoco as f
import gn
import guard
import kern
import anneal
import progressive

import sys
import time

import numpy as np

F4 = np.float32
N, DIM = f.N, f.DIM


class Shaped(gn.Problem):
    def __init__(self, ref, edges, noise, knee):
        super().__init__(ref, edges)
        self.noise, self.knee = noise, knee
        have, self.below = np.eye(N), np.zeros((N - 1, N))
        for k in range(N - 2, -1, -1):
            p, c = self.edges[k]
            have[p] += have[c]
            self.below[k] = have[p]

    def value(self, theta, w, grad=False):
        if not self.noise:
            self.pen = None
            return super().value(theta, w, grad)
        R, B, C = w.shape
        u, T = kern.frames(np.asarray(theta, np.float64), self.edges, tangents=grad)
        P = kern.project(u).reshape(R, B, DIM)
        y = np.concatenate([w[r].T @ P[r] for r in range(R)])
        ym = y @ self.M
        gram = y @ y.T
        self.e2 = float(np.sum(gram**2) - 2.0 * np.sum(y * ym) + self.M2)
        q = np.concatenate([w[r] @ y[r * C : (r + 1) * C] for r in range(R)])
        s2 = np.sum(q * q, 1)[:, None]
        a2 = u**2 @ self.below.T
        H = 4.0 * a2 * s2
        self.forecast = self.noise * float(np.sum(H / (1 + H / self.knee)))
        val = self.e2 + self.forecast
        if not grad:
            return val, None
        self.shape, self.w, self.u = w.shape, w.astype(F4), u.astype(F4)
        self.T, self.P = T.astype(F4), P.astype(F4)
        self.y, self.gram = y.astype(F4), gram.astype(F4)
        d = 4.0 * self.noise / (1 + H / self.knee) ** 2
        pen_u = s2 * (d @ self.below)
        pen_b = np.sum(d * a2, 1)[:, None]
        z = 2.0 * (gram @ y - ym)
        gq = pen_b * q
        z += np.concatenate([w[r].T @ gq[r * B : (r + 1) * B] for r in range(R)])
        gw = np.stack([P[r] @ z[r * C : (r + 1) * C].T + gq[r * B : (r + 1) * B] @ y[r * C : (r + 1) * C].T for r in range(R)])
        back = np.concatenate([w[r] @ z[r * C : (r + 1) * C] for r in range(R)])
        gt = kern.cotangent(T, kern.pull(u, back) + pen_u * u)
        self.pen = (pen_u.astype(F4), pen_b.astype(F4))
        return val, (gt, gw)

    def curvature(self, dtheta, dw):
        gt, gw = super().curvature(dtheta, dw)
        if self.pen is not None:
            R, B, C = self.shape
            gt = gt + kern.cotangent(self.T, self.pen[0] * kern.tangent(self.T, dtheta))
            for r in range(R):
                s = slice(r * C, (r + 1) * C)
                gw[r] += self.pen[1][r * B : (r + 1) * B] * (dw[r] @ self.gram[s, s])
        return gt, gw


def shaped(ref, theta, w, edges, brot, noise, knee, log=print):
    P = progressive.Progressive(ref, theta, w, edges, brot, log=log)
    P.prob = Shaped(ref, edges, noise * P.step**2 / 12, knee)
    P.linearize()
    return P


def stats(P):
    H = P.diag
    return dict(e2=1e3 * P.prob.e2**0.5, forecast=1e3 * P.prob.forecast**0.5, mean_log2_H=float(np.log2(H + 1e-12).mean()), stiff_1em3=int((H > 1e-3).sum()), trace=float(H.sum()))


if __name__ == "__main__":
    name, tree, tag = sys.argv[1:4]
    opt = dict(noise=1.0, knee=1e-4, steps=60, itmax=60, brot=7)
    opt.update((k, float(v)) for k, v in (a.split("=") for a in sys.argv[4:]))
    ref = f.Ref()
    th, w, e, _ = anneal.start(name, tree)
    P = shaped(ref, th, w, e, int(opt["brot"]), opt["noise"], opt["knee"])
    P.damp = 1e-5
    t0 = time.time()
    show = lambda k: print(f"{k:4d}", {a: (round(b, 4) if isinstance(b, float) else b) for a, b in stats(P).items()}, f"total {1e3 * P.val**0.5:.3f} damp {P.damp:.0e} cg {P.cg} {time.time() - t0:.0f}s", flush=True)
    show(0)
    zero = np.zeros(P.theta.shape)
    for k in range(1, int(opt["steps"]) + 1):
        before = P.val
        if not P.stage(zero, int(opt["itmax"]), tol=0.03):
            break
        if k % 5 == 0 or k == 1:
            show(k)
            np.savez(guard.WORK / f"cont-{tag}.npz", theta=P.theta, w=P.w, edges=P.edges, e2=P.prob.e2**0.5)
        if 1 - P.val / before < 2e-4:
            break
    show(k)
    np.savez(guard.WORK / f"cont-{tag}.npz", theta=P.theta, w=P.w, edges=P.edges, e2=P.prob.e2**0.5)
