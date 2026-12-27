# SPDX-License-Identifier: Apache-2.0
"""Levenberg-Marquardt / Gauss-Newton-CG for the two-body fit.

Residual  R(theta, w) = V V^T - G   (P x P, symmetric),  loss = ||R||_F^2.

Jacobian action on a tangent (dtheta, dw):
    dV  = sum_b dw_rbc p(u_rb) + w_rbc Dp(u_rb)[du_rb],  du = Dtheta u(theta)[dtheta]
    J d = dV V^T + V dV^T
Gauss-Newton matrix:
    J^T J d = J_V^T( 2 dV (V^T V) + 2 V (dV^T V) )
so a CG iteration costs O(P K^2) and never touches a P x P matrix; only the
right-hand side  J^T R = J_V^T(2 R V)  needs the residual.
"""
from __future__ import annotations

import math
import time

import numpy as np
import torch

from .core import Kernels, _batches


def decode_jvp(theta, dtheta, edges):
    """Forward-mode tangent of the Givens decode: returns (u, du)."""
    shp = theta.shape[:-1]
    t2 = theta.reshape(-1, theta.shape[-1])
    d2 = dtheta.reshape(-1, theta.shape[-1])
    c, s = torch.cos(t2), torch.sin(t2)
    n = t2.shape[0]
    v = torch.zeros(n, 76, device=theta.device, dtype=theta.dtype)
    dv = torch.zeros_like(v)
    v[:, 0] = 1.0
    for ks, ps, qs in _batches(edges, theta.device):
        a, da = v[:, ps], dv[:, ps]
        ck, sk, dk = c[:, ks], s[:, ks], d2[:, ks]
        v[:, qs] = a * sk
        v[:, ps] = a * ck
        dv[:, qs] = da * sk + a * ck * dk
        dv[:, ps] = da * ck - a * sk * dk
    return v.reshape(*shp, 76), dv.reshape(*shp, 76)


def decode_amp(theta, edges):
    """Incoming parent amplitude |a_t| of every rotation (the chart metric)."""
    t2 = theta.reshape(-1, theta.shape[-1])
    c, s = torch.cos(t2), torch.sin(t2)
    v = torch.zeros(t2.shape[0], 76, device=theta.device, dtype=theta.dtype)
    v[:, 0] = 1.0
    amp = torch.empty_like(t2)
    for ks, ps, qs in _batches(edges, theta.device):
        a = v[:, ps]
        amp[:, ks] = a
        v[:, qs] = a * s[:, ks]
        v[:, ps] = a * c[:, ks]
    return amp.reshape(theta.shape)


class LMSolver:
    """LM-CG on (theta, w) with optional diagonal penalties and frozen angles.

    total loss = ||R||^2 + sum pen_th (theta - tgt_th)^2 + sum pen_w (w - tgt_w)^2
    ``free_th`` (0/1 mask) freezes angles (e.g. already quantized ones).
    """

    def __init__(self, K: Kernels, theta, w, edges, fix_theta=False):
        self.K = K
        dev = K.device
        self.edges = tuple(map(tuple, np.asarray(edges).tolist()))
        self.th = torch.tensor(theta, device=dev, dtype=torch.float32)
        self.w = torch.tensor(w, device=dev, dtype=torch.float32)
        self.R, self.B, self.C = self.w.shape
        self.mu = 1e-3
        self.free_th = torch.zeros_like(self.th) if fix_theta else torch.ones_like(self.th)
        self.pen_th = torch.zeros_like(self.th)
        self.tgt_th = torch.zeros_like(self.th)
        self.pen_w = torch.zeros_like(self.w)
        self.tgt_w = torch.zeros_like(self.w)
        self._refresh()

    @property
    def fix_theta(self):
        return not bool(self.free_th.any())

    # -- state ---------------------------------------------------------------
    def penalty(self, th=None, w=None):
        th = self.th if th is None else th
        w = self.w if w is None else w
        return float((self.pen_th * (th - self.tgt_th) ** 2).sum() + (self.pen_w * (w - self.tgt_w) ** 2).sum())

    def _refresh(self):
        K = self.K
        self.u = K.decode(self.th, self.edges)
        self.Pk = K.pack(self.u)                                  # R,B,P
        self.V = torch.einsum("rbp,rbc->prc", self.Pk, self.w).reshape(self.Pk.shape[-1], -1)
        self.Rm = self.V @ self.V.T - K.G
        self.loss = float((self.Rm * self.Rm).sum())
        self.total = self.loss + self.penalty()
        self.VtV = self.V.T @ self.V
        # Jacobi estimates of diag(J^T J)
        Z = torch.einsum("prc,rbc->rbp", self.V.reshape(-1, self.R, self.C), self.w)  # z_rb = V_r w_rb
        zn = (Z * Z).sum(-1)                                     # R,B
        amp = decode_amp(self.th, self.edges)
        self.amp = amp
        self.Dth = 4.0 * amp * amp * zn[..., None] + 1e-12
        xn = (self.V * self.V).sum(0).reshape(self.R, self.C)    # ||x_rc||^2
        px = torch.einsum("rbp,prc->rbc", self.Pk, self.V.reshape(-1, self.R, self.C))
        self.Dw = 2.0 * xn[:, None, :] + 2.0 * px * px + 1e-12

    def _snapshot(self):
        return (self.th, self.w, self.loss, self.total, self.u, self.Pk, self.V, self.Rm, self.VtV,
                self.Dth, self.Dw, self.amp)

    def _restore(self, st):
        (self.th, self.w, self.loss, self.total, self.u, self.Pk, self.V, self.Rm, self.VtV,
         self.Dth, self.Dw, self.amp) = st

    def error2(self):
        return math.sqrt(self.loss)

    # -- Jacobian pieces -----------------------------------------------------
    def JV(self, dth, dw):
        """dV (P, K) for a tangent."""
        K = self.K
        out = torch.einsum("rbp,rbc->prc", self.Pk, dw)
        if dth is not None:
            _, du = decode_jvp(self.th, dth, self.edges)
            sc = K.sc
            dP = (self.u[..., K.ii] * du[..., K.jj] + du[..., K.ii] * self.u[..., K.jj]) * sc
            out = out + torch.einsum("rbp,rbc->prc", dP, self.w)
        return out.reshape(out.shape[0], -1)

    def JVt(self, GV, need_th=True):
        """Adjoint of JV: GV (P, K) -> (gth, gw)."""
        K = self.K
        GV3 = GV.reshape(GV.shape[0], self.R, self.C)
        gw = torch.einsum("rbp,prc->rbc", self.Pk, GV3)
        gth = torch.zeros_like(self.th)
        if need_th:
            gP = torch.einsum("prc,rbc->rbp", GV3, self.w)        # dL/dp_rb
            gPs = gP * K.sc
            gu = torch.zeros_like(self.u)
            gu.index_add_(-1, K.ii, gPs * self.u[..., K.jj])
            gu.index_add_(-1, K.jj, gPs * self.u[..., K.ii])
            th = self.th.detach().requires_grad_(True)
            uu = K.decode(th, self.edges)
            (gth,) = torch.autograd.grad(uu, th, grad_outputs=gu)
            gth = gth * self.free_th
        return gth, gw

    def JtJ(self, dth, dw):
        need = not self.fix_theta
        dV = self.JV(dth if need else None, dw)
        Y = 2.0 * (dV @ self.VtV + self.V @ (dV.T @ self.V))
        return self.JVt(Y, need_th=need)

    def grad(self):
        """J^T R + penalty gradient / 2 (half the gradient of the total loss)."""
        gth, gw = self.JVt(2.0 * (self.Rm @ self.V), need_th=not self.fix_theta)
        gth = gth + self.free_th * self.pen_th * (self.th - self.tgt_th)
        gw = gw + self.pen_w * (self.w - self.tgt_w)
        return gth, gw

    # -- LM step ---------------------------------------------------------------
    def step(self, cg_iters=25):
        self.total = self.loss + self.penalty()   # penalties may have changed
        gth, gw = self.grad()

        def dot(a, b):
            return float((a[0] * b[0]).sum() + (a[1] * b[1]).sum())

        free = self.free_th
        Dth = self.Dth * free + (1.0 - free)
        Dw = self.Dw

        def apply_damped(x):
            jt, jw = self.JtJ(x[0] * free, x[1])
            return ((jt + self.pen_th * x[0] + self.mu * Dth * x[0]) * free + (1.0 - free) * x[0],
                    jw + self.pen_w * x[1] + self.mu * Dw * x[1])

        def prec(r):
            return (r[0] / ((1 + self.mu) * Dth + self.pen_th), r[1] / ((1 + self.mu) * Dw + self.pen_w))

        b = (-gth * free, -gw)
        x = (torch.zeros_like(self.th), torch.zeros_like(self.w))
        r = (b[0].clone(), b[1].clone())
        zv = prec(r)
        p = (zv[0].clone(), zv[1].clone())
        rz = dot(r, zv)
        rz0 = rz
        for it in range(cg_iters):
            Ap = apply_damped(p)
            alpha = rz / max(dot(p, Ap), 1e-300)
            x = (x[0] + alpha * p[0], x[1] + alpha * p[1])
            r = (r[0] - alpha * Ap[0], r[1] - alpha * Ap[1])
            zv = prec(r)
            rz_new = dot(r, zv)
            if rz_new < 1e-10 * rz0:
                break
            beta = rz_new / rz
            p = (zv[0] + beta * p[0], zv[1] + beta * p[1])
            rz = rz_new
        st = self._snapshot()
        self.th = self.th + x[0] * free
        self.w = self.w + x[1]
        self._refresh()
        if self.total < st[3]:
            self.mu = max(self.mu / 3.0, 1e-9)
            return True
        self._restore(st)
        self.mu = min(self.mu * 4.0, 1e6)
        return False

    def run(self, steps=50, cg_iters=25, log_every=5, tag="", time_limit=None):
        t0 = time.time()
        for k in range(steps):
            ok = self.step(cg_iters=cg_iters)
            if log_every and (k % log_every == 0 or k == steps - 1):
                pen = self.total - self.loss
                print(f"  {tag} LM {k}: error_2 ~ {self.error2():.6f} pen={pen:.3e} mu={self.mu:.2e} "
                      f"{'acc' if ok else 'rej'} ({time.time() - t0:.1f}s)", flush=True)
            if time_limit and time.time() - t0 > time_limit:
                break
        return self.numpy()

    def set_theta(self, theta):
        self.th = torch.as_tensor(theta, device=self.K.device, dtype=torch.float32).clone()
        self._refresh()

    def set_w(self, w):
        self.w = torch.as_tensor(w, device=self.K.device, dtype=torch.float32).clone()
        self._refresh()

    def numpy(self):
        return self.th.double().cpu().numpy(), self.w.double().cpu().numpy()
