# SPDX-License-Identifier: Apache-2.0
"""Exact Hessian products for ||Y'Y - M||_F^2 in the tree angles and weights.

Beyond Gauss-Newton there are four residual terms, with Z0 = 2 Y (Y'Y - M):
  2 dY (Y'Y - M)               residual seen by the change of the factor itself
  dP Z0' and pull(u, dw Z0)    angle-weight coupling
  2 unpack(w Z0) du            curvature of the projector u u'
  -(g_u . u) summed below k    curvature of the rotation, nonzero below locked angles
M acts through its leading RANK eigenpairs in these products only.

Usage: newton.py check | newton.py run <solution> <tree> <count> <seconds> <itmax>
"""
import femoco as f
import gn
import guard
import kern
import anneal
import progressive

import json
import sys
import time

import numpy as np

F4 = np.float32
N, DIM = f.N, f.DIM
RANK = 600


class Newton(gn.Problem):
    def __init__(self, ref, edges):
        super().__init__(ref, edges)
        d, v = np.load(guard.WORK / "eigval.npy")[:RANK], np.load(guard.WORK / "eigvec32.npy", mmap_mode="r")[:, :RANK]
        self.V = np.ascontiguousarray(v, F4)
        self.VL = (self.V * d.astype(F4)).T.copy()
        have, self.below = np.eye(N), np.zeros((N - 1, N))
        for k in range(N - 2, -1, -1):
            p, c = self.edges[k]
            have[p] += have[c]
            self.below[k] = have[p]

    def value(self, theta, w, grad=False):
        R, B, C = w.shape
        u, T = kern.frames(np.asarray(theta, np.float64), self.edges, tangents=grad)
        P = kern.project(u).reshape(R, B, DIM)
        y = np.concatenate([w[r].T @ P[r] for r in range(R)])
        ym = y @ self.M
        gram = y @ y.T
        val = float(np.sum(gram**2) - 2.0 * np.sum(y * ym) + self.M2)
        if not grad:
            return val, None
        self.shape, self.w, self.u = w.shape, w.astype(F4), u.astype(F4)
        self.T, self.P = T.astype(F4), P.astype(F4)
        self.y, self.gram = y.astype(F4), gram.astype(F4)
        z = 2.0 * (gram @ y - ym)
        gw = np.stack([P[r] @ z[r * C : (r + 1) * C].T for r in range(R)])
        back = np.concatenate([w[r] @ z[r * C : (r + 1) * C] for r in range(R)])
        gu = kern.pull(u, back)
        self.z0, self.back0 = z.astype(F4), back.astype(F4)
        self.turn = (-(gu * u) @ self.below.T).astype(F4)
        return val, (kern.cotangent(T, gu), gw)

    exact = True

    def curvature(self, dtheta, dw):
        if not self.exact:
            return super().curvature(dtheta, dw)
        R, B, C = self.shape
        du = kern.tangent(self.T, dtheta)
        dP = kern.dproject(self.u, du).reshape(R, B, DIM)
        dy = np.concatenate([dw[r].T @ self.P[r] + self.w[r].T @ dP[r] for r in range(R)])
        cross = self.y @ dy.T
        z = (cross + cross.T) @ self.y
        z += self.gram @ dy
        z -= (dy @ self.V) @ self.VL
        z *= 2.0
        back = np.empty((R * B, DIM), F4)
        gw = np.empty((R, B, C), F4)
        for r in range(R):
            s, t = slice(r * C, (r + 1) * C), slice(r * B, (r + 1) * B)
            back[t] = self.w[r] @ z[s] + dw[r] @ self.z0[s]
            gw[r] = self.P[r] @ z[s].T + dP[r] @ self.z0[s].T
        gu = kern.pull(self.u, back) + kern.pull(du, self.back0)
        return kern.cotangent(self.T, gu) + self.turn * dtheta, gw


def steihaug(prob, rhs_t, rhs_w, free, diag_t, wfac, mu_t, mu_w, tol, itmax):
    """gn.pcg, but stop at the first direction of nonpositive curvature."""
    dt = np.where(free, 1.0 / (diag_t + mu_t), 0.0).astype(F4)
    inv = [1.0 / (4.0 * np.outer(e1, e2) + mu_w).astype(F4) for e1, _, e2, _ in wfac]

    def prec(rt, rw):
        zw = np.empty_like(rw)
        for r, (_, v1, _, v2) in enumerate(wfac):
            zw[r] = v1 @ ((v1.T @ rw[r] @ v2) * inv[r]) @ v2.T
        return rt * dt, zw

    rt, rw = np.where(free, rhs_t, 0.0).astype(F4), rhs_w.astype(F4)
    xt, xw = np.zeros_like(rt), np.zeros_like(rw)
    zt, zw = prec(rt, rw)
    pt, pw = zt.copy(), zw.copy()
    rz = start = float(np.vdot(rt, zt) + np.vdot(rw, zw))
    for k in range(1, itmax + 1):
        at, aw = prob.curvature(pt, pw)
        at = np.where(free, at + F4(1) * mu_t.astype(F4) * pt, F4(0))
        aw += F4(mu_w) * pw
        den = float(np.vdot(pt, at) + np.vdot(pw, aw))
        if den <= 0:
            return xt, xw, k, True
        alpha = F4(rz / den)
        xt += alpha * pt
        xw += alpha * pw
        rt -= alpha * at
        rw -= alpha * aw
        zt, zw = prec(rt, rw)
        new = float(np.vdot(rt, zt) + np.vdot(rw, zw))
        if new <= tol**2 * start:
            break
        beta = F4(new / rz)
        pt = zt + beta * pt
        pw = zw + beta * pw
        rz = new
    return xt, xw, k, False


class NewtonLock(progressive.Progressive):
    def __init__(self, ref, theta, w, edges, brot, log=print):
        super().__init__(ref, theta, w, edges, brot, log)
        self.prob = Newton(ref, edges)
        self.linearize()

    def newton_step(self, itmax, tol=0.03, tries=8):
        """Additive angle update with the exact quadratic model."""
        wfac = self.prob.weight_factors()
        mean = float(np.mean([4 * e1.mean() * e2.mean() for e1, _, e2, _ in wfac]))
        for t in range(tries):
            add = self.damp + 1e-6 * self.diag
            xt, xw, k, neg = steihaug(self.prob, -self.gt, -self.gw, ~self.frozen, self.diag, wfac, add, mean * (1e-7 + 0.1 * self.damp), tol, itmax)
            self.cg += k + 1
            at, aw = self.prob.curvature(xt, xw)
            model = -2 * float(np.sum(self.gt * xt) + np.sum(self.gw * xw)) - float(np.sum(at * xt) + np.sum(aw * xw))
            th, w = self.theta + np.clip(xt, -0.5, 0.5), self.w + xw
            gain = (self.val - self.prob.value(th, w)[0]) / max(model, 1e-30)
            self.info = f"gain {gain:6.3f} cg {k:3d}{' negative curvature' if neg else ''} try {t + 1} max move {abs(xt).max():.2f}"
            if model > 0 and gain > 0.05:
                self.theta, self.w = th, w
                self.linearize()
                self.damp = float(np.clip(self.damp * (0.3 if gain > 0.75 and not neg else 1.0 if gain > 0.4 else 3.0), 1e-12, 1.0))
                return True
            self.damp = max(self.damp * 8.0, 1e-9)
        return False


def check():
    ref = f.Ref()
    th, w, e, _ = anneal.start("cold43", "sat1e-04-cold43")
    rng = np.random.default_rng(0)
    P = Newton(ref, e)
    P.value(th, w, grad=True)
    dt, dw = rng.standard_normal(th.shape), 0.3 * rng.standard_normal(w.shape)
    ht, hw = P.curvature(dt.astype(F4), dw.astype(F4))
    gn_t, gn_w = gn.Problem.curvature(P, dt.astype(F4), dw.astype(F4))
    q = lambda a, b: float(np.sum(a * dt) + np.sum(b * dw))
    exact, plain = q(ht, hw), q(gn_t, gn_w)
    h = 3e-5
    v0, vp, vm = (P.value(th + s * h * dt, w + s * h * dw)[0] for s in (0, 1, -1))
    print("quadratic form: finite difference", (vp + vm - 2 * v0) / (2 * h * h), "exact Hessian", exact, "Gauss-Newton", plain)
    t0 = time.time()
    for _ in range(5):
        P.curvature(dt.astype(F4), dw.astype(F4))
    t1 = time.time()
    for _ in range(5):
        gn.Problem.curvature(P, dt.astype(F4), dw.astype(F4))
    print("seconds per product: exact", (t1 - t0) / 5, "Gauss-Newton", (time.time() - t1) / 5)


def run(name, tree, count, seconds, itmax):
    th, w, e, _ = anneal.start(name, tree)
    P = NewtonLock(f.Ref(), th, w, e, 7)
    base = P.val
    P.freeze(count)
    hist, t0, k = [(0, 0.0, 1e3 * P.val**0.5)], time.time(), 0
    P.damp = 1e-7
    while time.time() - t0 < seconds:
        k += 1
        P.prob.exact = k > 12
        if k <= 12:
            ok, P.info = P.stage(np.zeros(P.theta.shape), 60, tol=0.03), 'Gauss-Newton'
            P.damp = max(P.damp, 1e-8)
        else:
            ok = P.newton_step(itmax, 0.03)
        hist.append((P.cg, time.time() - t0, 1e3 * P.val**0.5))
        print(f"step {k:3d} e2 {hist[-1][2]:8.4f} mHa  price {(P.val - base) / count / (P.step**2 / 12):.2e}  damp {P.damp:.0e}  {P.info}  cg {P.cg} {hist[-1][1]:.0f}s", flush=True)
        if not ok:
            break
    json.dump(dict(solution=name, tree=tree, count=count, itmax=itmax, history=hist), open(guard.WORK / f"newton-{name}-{count}-{itmax}.json", "w"))


if __name__ == "__main__":
    if sys.argv[1] == "check":
        check()
    else:
        run(sys.argv[2], sys.argv[3], int(sys.argv[4]), float(sys.argv[5]), int(sys.argv[6]))
