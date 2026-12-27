# SPDX-License-Identifier: Apache-2.0
"""Fixed-word solver: exact constrained refit of (w, W) on a (masked) subset of words.

Rows (angle words) are fixed -> vectors u are fixed.  Optional masks drop two-body
vectors (r, b) and copies (r, c) (their weights are forced to 0, so the shape can be
compacted afterwards).  Solves
    min lambda_eff^2   s.t.  error_1 <= eps1, error_2 <= eps2, E_gap >= floor + margin
(PHR augmented Lagrangian, L-BFGS-B, exact official formulas; error_2 residual in fp32
relative to an fp64 anchor, re-anchored every outer iteration; 76x76 eigh on CPU).
"""
from __future__ import annotations

import time

import numpy as np
import torch
torch.set_num_threads(2)
from scipy.optimize import linear_sum_assignment, minimize

import ref as RF

torch.backends.cuda.matmul.allow_tf32 = False


class _EigvalsCPU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, A):
        a = A.detach().cpu().numpy()
        lam, vec = np.linalg.eigh(0.5 * (a + a.T))
        ctx.vec = vec
        ctx.dev = A.device
        out = torch.tensor(lam, device=A.device, dtype=A.dtype)
        ctx.vec_t = torch.tensor(vec, device=A.device, dtype=A.dtype)
        return out

    @staticmethod
    def backward(ctx, g):
        V = ctx.vec_t
        return (V * g[None, :]) @ V.T


def eig_cpu(A):
    return _EigvalsCPU.apply(A)


class FixedWords:
    def __init__(self, u, ob, w0, W0, ref=None, dev="cuda", bmask=None, cmask=None):
        """u (R,B,N) two-body vectors, ob (N,N) one-body rows, w0 (R,B,C), W0 (R,C).

        bmask (R,B) bool keep-mask of vectors, cmask (R,C) bool keep-mask of copies.
        """
        self.dev = torch.device(dev)
        ref = RF.load() if ref is None else ref
        self.ref = ref
        self.R, self.B, self.C = w0.shape
        self.G64 = torch.tensor(ref["G"], device=self.dev, dtype=torch.float64)
        self.h = torch.tensor(ref["h"], device=self.dev, dtype=torch.float64)
        self.const = float(ref["const"])
        self.sc64 = torch.tensor(RF.SCALE, device=self.dev, dtype=torch.float64)
        self.pair = torch.tensor(RF.PAIR, device=self.dev)
        u = np.asarray(u, np.float64)
        u = u / np.linalg.norm(u, axis=-1, keepdims=True)
        ob = np.asarray(ob, np.float64)
        ob = ob / np.linalg.norm(ob, axis=-1, keepdims=True)
        self.ob = torch.tensor(ob, device=self.dev)
        Pk = RF.pack(u)
        self.Pk = torch.tensor(Pk, device=self.dev)               # R,B,P fp64
        self.bmask = np.ones((self.R, self.B), bool) if bmask is None else np.asarray(bmask, bool)
        self.cmask = np.ones((self.R, self.C), bool) if cmask is None else np.asarray(cmask, bool)
        wm = self.bmask[:, :, None] & self.cmask[:, None, :]
        self.wmask = wm
        self.widx = np.flatnonzero(wm.ravel())                    # free weight entries
        self.cidx = np.flatnonzero(self.cmask.ravel())            # free copies (for w_B)
        self.nw = len(self.widx)
        self.nc = len(self.cidx)
        self.widx_t = torch.tensor(self.widx, device=self.dev)
        self.cidx_t = torch.tensor(self.cidx, device=self.dev)
        self.set_start(w0, W0)
        self.assign = None

    # variables -----------------------------------------------------------
    def set_start(self, w0, W0):
        w0 = np.where(self.wmask, w0, 0.0)
        W0 = np.where(self.cmask, W0, 0.0)
        wB0 = W0 + w0.sum(axis=1)
        wf = w0.ravel()[self.widx]
        cf = wB0.ravel()[self.cidx]
        self.x0 = np.concatenate([np.maximum(wf, 0), np.maximum(-wf, 0), np.maximum(cf, 0), np.maximum(-cf, 0)])

    def unpack(self, x):
        nw, nc = self.nw, self.nc
        wp, wn = x[:nw], x[nw:2 * nw]
        cp, cn = x[2 * nw:2 * nw + nc], x[2 * nw + nc:]
        R, B, C = self.R, self.B, self.C
        w = torch.zeros(R * B * C, device=self.dev, dtype=x.dtype).index_put((self.widx_t,), wp - wn).view(R, B, C)
        l1f = torch.zeros(R * B * C, device=self.dev, dtype=x.dtype).index_put((self.widx_t,), wp + wn).view(R, B, C)
        wB = torch.zeros(R * C, device=self.dev, dtype=x.dtype).index_put((self.cidx_t,), cp - cn).view(R, C)
        awB = torch.zeros(R * C, device=self.dev, dtype=x.dtype).index_put((self.cidx_t,), cp + cn).view(R, C)
        W = wB - w.sum(dim=1)
        W = W * torch.tensor(self.cmask, device=self.dev, dtype=x.dtype)
        return w, W, l1f.sum(dim=1), awB

    def Vmat(self, w):
        return torch.einsum("rbp,rbc->prc", self.Pk, w).reshape(self.Pk.shape[-1], -1)

    def anchor(self, xnp):
        with torch.no_grad():
            w, W, _, _ = self.unpack(torch.tensor(xnp, device=self.dev, dtype=torch.float64))
            V0 = self.Vmat(w)
            F0 = V0 @ V0.T - self.G64
        self.V0_64 = V0
        self.V0 = V0.float()
        self.F0 = F0.float()

    def metrics(self, x, exact=False, assign=None):
        w, W, l1, awB = self.unpack(x)
        V = self.Vmat(w)
        if exact:
            e2 = torch.linalg.norm(V @ V.T - self.G64)
        else:
            D = (V - self.V0_64).float()
            F = self.F0 + D @ self.V0.T + self.V0 @ D.T + D @ D.T
            e2 = torch.linalg.norm(F).double()
        Xm = (V / self.sc64[:, None]).T[:, self.pair]
        h1p = self.h - torch.einsum("k,kpq->pq", W.reshape(-1), Xm)
        h1p = 0.5 * (h1p + h1p.T)
        lam = eig_cpu(h1p)
        if assign is None:
            a = h1p.detach().cpu().numpy()
            _, vec = np.linalg.eigh(0.5 * (a + a.T))
            ov = np.abs(self.ob.cpu().numpy() @ vec)
            qi, ii = linear_sum_assignment(-ov)
            assign = np.empty(RF.N, dtype=np.int64)
            assign[qi] = ii
        ml = lam[torch.as_tensor(assign, device=self.dev)]
        e1 = torch.linalg.norm(torch.einsum("j,jp,jq->pq", ml, self.ob, self.ob) - h1p)
        lam1 = lam.abs().sum()
        lam2 = 0.25 * ((l1 + awB) ** 2).sum()
        Lam = lam1 + lam2
        Eg = self.const + lam.abs().sum() - lam.sum() + 0.5 * (W ** 2).sum()
        return dict(e1=e1, e2=e2, Lam=Lam, lam1=lam1, lam2=lam2, Eg=Eg, leff2=Eg * (2 * Lam - Eg),
                    pos=(lam.clamp(min=0)).sum()), assign

    def solve(self, eps1=0.02, eps2=0.02, margin=5e-8, outer=15, inner=300, rho=30.0, x=None,
              log=print, mu=None, f0=None, stop_rel=1e-9):
        x = self.x0.copy() if x is None else x
        floor = RF.E_GAP_FLOOR + margin
        mu = np.zeros(3) if mu is None else np.array(mu, float)
        if f0 is None:
            with torch.no_grad():
                d0, _ = self.metrics(torch.tensor(x, device=self.dev), exact=True)
            f0 = float(d0["leff2"])
        bounds = [(0, None)] * len(x)
        n = [0]
        st = {}

        def cons(d):
            return [(d["e1"] / eps1) ** 2 - 1.0, (d["e2"] / eps2) ** 2 - 1.0, floor - d["Eg"]]

        def fg(xnp):
            xt = torch.tensor(xnp, device=self.dev, dtype=torch.float64, requires_grad=True)
            d, _ = self.metrics(xt, assign=st["assign"])
            g = cons(d)
            L = d["leff2"] / f0
            for i in range(3):
                t = torch.clamp(mu[i] + rho * g[i], min=0.0)
                L = L + (t ** 2 - mu[i] ** 2) / (2 * rho)
            L.backward()
            n[0] += 1
            return float(L.detach()), xt.grad.detach().cpu().numpy()

        best = None
        t0 = time.time()
        prev = None
        for it in range(outer):
            self.anchor(x)
            with torch.no_grad():
                _, st["assign"] = self.metrics(torch.tensor(x, device=self.dev), exact=True)
            res = minimize(fg, x, jac=True, method="L-BFGS-B", bounds=bounds,
                           options=dict(maxiter=inner, maxcor=20, ftol=1e-16, gtol=1e-13))
            x = res.x
            with torch.no_grad():
                d, _ = self.metrics(torch.tensor(x, device=self.dev), exact=True)
            g = [float(v) for v in cons(d)]
            for i in range(3):
                mu[i] = max(0.0, mu[i] + rho * g[i])
            feas = float(d["e1"]) <= eps1 and float(d["e2"]) <= eps2 and float(d["Eg"]) >= floor
            leff = float(torch.sqrt(d["leff2"]))
            log("  outer %2d nfev %5d e1 %.7f e2 %.7f Eg-fl %+.2e Lam %.5f pos %.4f leff %.6f feas %s %.0fs" % (
                it, n[0], float(d["e1"]), float(d["e2"]), float(d["Eg"]) - RF.E_GAP_FLOOR, float(d["Lam"]),
                float(d["pos"]), leff, feas, time.time() - t0))
            if feas and (best is None or float(d["leff2"]) < best[0]):
                best = (float(d["leff2"]), x.copy())
            if prev is not None and feas and abs(prev - leff) < stop_rel * leff:
                break
            prev = leff
        return x, best, mu

    def export(self, x):
        with torch.no_grad():
            w, W, _, _ = self.unpack(torch.tensor(x, device=self.dev, dtype=torch.float64))
        return w.cpu().numpy(), W.cpu().numpy()
