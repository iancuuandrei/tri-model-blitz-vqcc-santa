# SPDX-License-Identifier: Apache-2.0
"""Gauss-Newton machinery for || Y(theta, w)^T Y(theta, w) - M ||_F on the CPU.

Unknowns are the Givens-tree angles of the two-body rows and the weights. All curvature
products use the K x K Gram form (K = R*C), so one product costs about 3 K^2 * 2926
multiply-adds instead of forming a 2926 x 2926 residual.
"""
import femoco as f
import kern

import time

import numpy as np

N, DIM = f.N, f.DIM
F4 = np.float32


class Problem:
    """Linearization point plus curvature products. theta: (R*B, 75) radians, w: (R, B, C)."""

    def __init__(self, ref, edges):
        self.M, self.edges = ref.M, np.asarray(edges)
        self.M2 = float(np.sum(ref.M**2))

    def value(self, theta, w, grad=False):
        """Squared error (float64); with grad=True also stores the linearization."""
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
        gt = kern.cotangent(T, kern.pull(u, back))
        return val, (gt, gw)

    def push(self, dtheta, dw):
        """dY for a parameter step. Either argument may be None."""
        R, B, C = self.shape
        dy = np.zeros((R * C, DIM), F4)
        if dtheta is not None:
            dP = kern.dproject(self.u, kern.tangent(self.T, dtheta)).reshape(R, B, DIM)
        for r in range(R):
            s = slice(r * C, (r + 1) * C)
            if dtheta is not None:
                dy[s] = self.w[r].T @ dP[r]
            if dw is not None:
                dy[s] += dw[r].T @ self.P[r]
        return dy

    def curvature(self, dtheta, dw):
        """J^T J applied to a step (J maps to the full symmetric residual)."""
        R, B, C = self.shape
        dy = self.push(dtheta, dw)
        z = (self.y @ dy.T) @ self.y
        z += self.gram @ dy
        z *= 2.0
        back = np.empty((R * B, DIM), F4)
        gw = np.empty((R, B, C), F4)
        for r in range(R):
            zr = z[r * C : (r + 1) * C]
            np.matmul(self.w[r], zr, out=back[r * B : (r + 1) * B])
            gw[r] = self.P[r] @ zr.T
        return kern.cotangent(self.T, kern.pull(self.u, back)), gw

    def step_norm(self, dtheta, dw):
        """|| J step ||^2 evaluated directly."""
        dy = self.push(dtheta, dw)
        cross = self.y @ dy.T
        return 2.0 * float(np.sum((self.gram @ dy) * dy)) + 2.0 * float(np.sum(cross * cross.T))

    def diagonal(self):
        """Exact diagonal of J^T J in theta, plus s_b = ||(w Y)_b|| and the entering amplitudes."""
        R, B, C = self.shape
        q = np.concatenate([self.w[r] @ self.y[r * C : (r + 1) * C] for r in range(R)])
        s2 = np.sum(q * q, 1)
        a2 = np.sum(self.T**2, 2)
        cross = kern.cotangent(self.T, 0.5 * kern.pull(self.u, q))
        return 4.0 * a2 * s2[:, None] + 8.0 * cross**2, np.sqrt(s2), np.sqrt(a2)

    def weight_factors(self):
        """Eigenbases of the per-group Kronecker model of the weight curvature."""
        R, B, C = self.shape
        u = self.u.reshape(R, B, N)
        fac = []
        for r in range(R):
            s = slice(r * C, (r + 1) * C)
            e1, v1 = np.linalg.eigh(((u[r] @ u[r].T) ** 2).astype(np.float64))
            e2, v2 = np.linalg.eigh(self.gram[s, s].astype(np.float64))
            fac.append((e1.clip(0), v1.astype(F4), e2.clip(0), v2.astype(F4)))
        return fac


def pcg(prob, rhs_t, rhs_w, free, diag_t, wfac, mu_t, mu_w, tol, itmax):
    """Solve (J^T J + damping) x = rhs on the free angles and all weights."""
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
    rz = float(np.vdot(rt, zt) + np.vdot(rw, zw))
    start = rz
    k = 0
    for k in range(1, itmax + 1):
        at, aw = prob.curvature(pt, pw)
        at = np.where(free, at + F4(mu_t) * pt, F4(0))
        aw += F4(mu_w) * pw
        den = float(np.vdot(pt, at) + np.vdot(pw, aw))
        if den <= 0:
            break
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
    return xt, xw, k


def retract(theta, step, edges, frozen=None):
    """Move the rows along their tangents, renormalize, re-encode. Frozen angles keep their values.

    Additive angle steps are badly nonlinear where the entering amplitude is tiny; vector
    steps are not. Both agree to first order.
    """
    u, T = kern.frames(np.asarray(theta, np.float64), edges)
    out = f.angles_of(f.unit(u + kern.tangent(T, step.astype(np.float64))), edges)
    if frozen is not None and frozen.any():
        # Re-encoding uses the nonnegative-radius gauge, so frozen values are compared after
        # encoding the unmoved rows the same way.
        out = np.where(frozen, f.angles_of(u, edges), out)
    return out


def solve(prob, theta, w, free=None, outer=20, tol=0.05, itmax=60, mu=1e-3, stop=1e-3, log=None, budget=1e9):
    """Levenberg-Marquardt with PCG and vector-space retraction. Returns theta, w, error (Ha), history."""
    free = np.ones(theta.shape, bool) if free is None else free
    moving = bool(free.any())
    t0 = time.time()
    val, (gt, gw) = prob.value(theta, w, grad=True)
    hist = [val**0.5]
    total = 0
    for it in range(outer):
        diag, _, _ = prob.diagonal()
        wfac = prob.weight_factors()
        scale_w = float(np.mean([4.0 * np.mean(e1) * np.mean(e2) for e1, _, e2, _ in wfac]))
        floor = 1e-10 * float(np.mean(diag))
        while True:
            xt, xw, k = pcg(prob, -gt, -gw, free, diag, wfac, mu * diag + floor, mu * scale_w * 1e-2, tol, itmax)
            total += k
            nt = retract(theta, xt, prob.edges, ~free) if moving else theta
            nw = w + xw.astype(np.float64)
            new, _ = prob.value(nt, nw)
            if new < val:
                break
            mu = max(mu * 6.0, 1e-7)
            if mu > 1e4:
                return theta, w, val**0.5, hist
        gain = 1.0 - new / val
        theta, w = nt, nw
        mu = max(mu * (0.3 if gain > 0.02 else 0.6), 1e-9)
        val, (gt, gw) = prob.value(theta, w, grad=True)
        hist.append(val**0.5)
        if log:
            log(f"   it {it:3d} e2 {1e3 * val**0.5:9.4f} mHa  mu {mu:.1e} cg {k} total {total} {time.time() - t0:.0f}s")
        if gain < stop or time.time() - t0 > budget:
            break
    return theta, w, val**0.5, hist

def test():
    """Finite-difference and symmetry checks, plus timing."""
    ref = f.Ref()
    tab = f.load_table(f.TABLES["guarded"])
    prob = Problem(ref, tab["edges"])
    theta = f.angles_of(tab["u"].reshape(-1, N), tab["edges"])
    w = tab["w"]
    val, (gt, gw) = prob.value(theta, w, grad=True)
    print("e2 mHa", 1e3 * val**0.5, "kernel rows vs official decode", float(abs(kern.frames(theta, tab["edges"], False)[0] - tab["u"].reshape(-1, N)).max()))
    rng = np.random.default_rng(0)
    dt, dw = rng.standard_normal(theta.shape), rng.standard_normal(w.shape) * 0.1
    h = 1e-6
    vp, vm = prob.value(theta + h * dt, w + h * dw)[0], prob.value(theta - h * dt, w - h * dw)[0]
    print("directional derivative fd", (vp - vm) / (4 * h), "analytic", float(np.sum(gt * dt) + np.sum(gw * dw)))

    def resid(th, ww):
        u, _ = kern.frames(th, tab["edges"], False)
        y = f.make_y(u.reshape(w.shape[0], w.shape[1], N), ww)
        return y.T @ y

    d = (resid(theta + 1e-5 * dt, w + 1e-5 * dw) - resid(theta - 1e-5 * dt, w - 1e-5 * dw)) / 2e-5
    ht, hw = prob.curvature(dt.astype(F4), dw.astype(F4))
    print("||J x||^2 direct", float(np.sum(d**2)), "x.Hx", float(np.sum(ht * dt) + np.sum(hw * dw)), "step_norm", prob.step_norm(dt.astype(F4), dw.astype(F4)))
    et, ew = rng.standard_normal(theta.shape).astype(F4), rng.standard_normal(w.shape).astype(F4)
    ht2, hw2 = prob.curvature(et, ew)
    print("symmetry", float(np.sum(ht * et) + np.sum(hw * ew)), float(np.sum(ht2 * dt) + np.sum(hw2 * dw)))
    diag, s, a = prob.diagonal()
    for (b, k) in [(0, 0), (5, 3), (700, 40), (1100, 74)]:
        e = np.zeros_like(et)
        e[b, k] = 1.0
        print("diag", (b, k), float(diag[b, k]), float(prob.curvature(e, None)[0][b, k]))
    t0 = time.time()
    for _ in range(20):
        prob.curvature(et, ew)
    t1 = time.time()
    for _ in range(3):
        prob.value(theta, w, grad=True)
    print("curvature product s", (t1 - t0) / 20, "value+grad s", (time.time() - t1) / 3)
    import guard
    print("peak GiB", guard.peak_gib())


if __name__ == "__main__":
    test()
