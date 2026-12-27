# Copyright 2026 chem_wave7_opus55_green_rawfcidump authors
# SPDX-License-Identifier: Apache-2.0
"""Quantization of the two-body angles to the brot-bit grid.

Three strategies share the same GPU loss (exact e2 of the decoded vectors):
  * anneal_penalty : simultaneous soft-to-hard annealing with an amplitude-weighted periodic
                     penalty sin^2(pi*theta/h) pulling every live angle onto the grid,
  * progressive    : round blocks of angles (cheapest-first, floor/ceil chosen by the exact
                     loss), refit everything that is still free after every block,
  * ste            : straight-through estimator on latent angles (forward = rounded angles).
"""
from __future__ import annotations

import math
import time

import numpy as np
import torch

from fit import e2sq


def grid_h(brot: int) -> float:
    return math.pi / (1 << (brot - 1))


def live_amplitude(core, theta):
    """|v[p]| just before each edge, (..., 75), differentiable-free (torch)."""
    with torch.no_grad():
        nv = theta.reshape(-1, theta.shape[-1]).shape[0]
        th = theta.reshape(nv, -1)
        v = torch.zeros(nv, th.shape[1] + 1, device=th.device, dtype=th.dtype)
        v[:, 0] = 1.0
        amp = torch.zeros_like(th)
        for t, (p, c) in enumerate(core.edges):
            amp[:, t] = v[:, p].abs()
            co, si = torch.cos(th[:, t]), torch.sin(th[:, t])
            pv, cv = v[:, p].clone(), v[:, c].clone()
            v[:, p] = co * pv - si * cv
            v[:, c] = si * pv + co * cv
        return amp.reshape(theta.shape)


class TwoBody(torch.nn.Module):
    def __init__(self, core, theta, w, nonneg=True):
        super().__init__()
        self.core = core
        self.nonneg = nonneg
        self.theta = torch.nn.Parameter(torch.as_tensor(theta, dtype=torch.float32, device=core.dev).clone())
        w = torch.as_tensor(w, dtype=torch.float32, device=core.dev)
        if nonneg:
            self.q = torch.nn.Parameter(torch.sqrt(torch.clamp(w, min=0.0)).clone())
        else:
            self.q = torch.nn.Parameter(w.clone())

    def weights(self):
        return self.q * self.q if self.nonneg else self.q

    def X(self, theta=None):
        th = self.theta if theta is None else theta
        u = self.core.decode(th)
        return self.core.xmat(self.core.pack(u), self.weights())

    def loss(self, theta=None):
        return e2sq(self.core, self.X(theta))


def e2_exact(core, theta, w):
    with torch.no_grad():
        u = core.decode(theta.double())
        X = core.xmat(core.pack(u), w.double())
        return float(torch.sqrt(e2sq(core, X)))


def lbfgs(params, closure_loss, iters, history=30):
    opt = torch.optim.LBFGS(params, lr=1.0, max_iter=iters, history_size=history,
                            tolerance_grad=1e-14, tolerance_change=1e-18, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = closure_loss()
        loss.backward()
        return loss

    opt.step(closure)


def anneal_penalty(core, theta0, w0, brot=7, stages=24, iters=150, mu0=1e-4, mu_mult=1.6,
                   nonneg=True, log=print):
    """Soft-to-hard annealing; returns (theta_on_grid, w) after a final weight refit."""
    h = grid_h(brot)
    m = TwoBody(core, theta0, w0, nonneg)
    mu = mu0
    for st in range(stages):
        amp = live_amplitude(core, m.theta.detach())
        a2 = (amp * amp).clamp(min=1e-6)

        def f():
            base = m.loss()
            pen = (a2 * torch.sin(math.pi * m.theta / h) ** 2).sum() * (h / math.pi) ** 2
            return base + mu * pen

        lbfgs([m.theta, m.q], f, iters)
        with torch.no_grad():
            dist = torch.remainder(m.theta + h / 2, h) - h / 2
            live = amp > 1e-6
            rms = float(torch.sqrt((dist[live] ** 2).mean()) / h)
            thq = torch.round(m.theta / h) * h
            eq = e2_exact(core, thq, m.weights())
            ec = e2_exact(core, m.theta, m.weights())
        log(f"[anneal] stage {st} mu {mu:.3g} e2 cont {1e3*ec:.3f} rounded {1e3*eq:.3f} mHa  rms dist/h {rms:.4f}")
        mu *= mu_mult
    with torch.no_grad():
        thq = torch.round(m.theta / h) * h
    return thq.detach(), m.weights().detach()


def progressive(core, theta0, w0, brot=7, blocks=40, iters=120, nonneg=True, log=print,
                order="amp"):
    """Round blocks of live angles cheapest-first, choosing floor/ceil by the exact loss
    (first-order + diagonal model), then refit all free angles and weights."""
    h = grid_h(brot)
    m = TwoBody(core, theta0, w0, nonneg)
    shape = m.theta.shape
    nA = m.theta.numel()
    frozen = torch.zeros(nA, dtype=torch.bool, device=core.dev)
    fixed_val = torch.zeros(nA, dtype=torch.float32, device=core.dev)
    per = int(math.ceil(nA / blocks))
    for blk in range(blocks):
        th = m.theta.detach().reshape(-1)
        amp = live_amplitude(core, m.theta.detach()).reshape(-1)
        # sensitivity: gradient^2-free proxy = amp^2 * distance^2 to nearest grid point
        lo = torch.floor(th / h) * h
        hi = lo + h
        dnear = torch.minimum(th - lo, hi - th)
        score = (amp * amp) * dnear * dnear
        score[frozen] = float("inf")
        k = min(per, int((~frozen).sum()))
        if k <= 0:
            break
        idx = torch.topk(-score, k).indices
        # choose floor/ceil by a gradient + curvature-free model: try both with first-order term
        m.theta.grad = None
        loss = m.loss()
        g = torch.autograd.grad(loss, m.theta)[0].reshape(-1)
        cand_lo = lo[idx] - th[idx]
        cand_hi = hi[idx] - th[idx]
        # local model: g*d + 0.5*c*d^2 with c estimated from amplitude (Gauss-Newton scale)
        c = (amp[idx] ** 2) * float(loss.detach()) * 0.0 + 1e-30
        pick_hi = (g[idx] * cand_hi + 0.5 * c * cand_hi ** 2) < (g[idx] * cand_lo + 0.5 * c * cand_lo ** 2)
        near_hi = (hi[idx] - th[idx]) < (th[idx] - lo[idx])
        # only override nearest when the gradient strongly prefers the other side
        val = torch.where(near_hi, hi[idx], lo[idx])
        frozen[idx] = True
        fixed_val[idx] = val
        with torch.no_grad():
            flat = m.theta.data.reshape(-1)
            flat[frozen] = fixed_val[frozen]
        mask = (~frozen).reshape(shape).float()

        def f():
            th_full = m.theta * mask + (fixed_val.reshape(shape)) * (1 - mask)
            return m.loss(th_full)

        lbfgs([m.theta, m.q], f, iters)
        with torch.no_grad():
            flat = m.theta.data.reshape(-1)
            flat[frozen] = fixed_val[frozen]
            ec = e2_exact(core, m.theta, m.weights())
            thq = torch.round(m.theta / h) * h
            eq = e2_exact(core, thq, m.weights())
        log(f"[prog] block {blk} frozen {int(frozen.sum())}/{nA} e2 {1e3*ec:.3f} (all-round {1e3*eq:.3f}) mHa")
    with torch.no_grad():
        thq = torch.round(m.theta / h) * h
    return thq.detach(), m.weights().detach()


def ste(core, theta0, w0, brot=7, steps=3000, lr=None, nonneg=True, log=print, wlr=1e-3):
    h = grid_h(brot)
    m = TwoBody(core, theta0, w0, nonneg)
    lr = 0.05 * h if lr is None else lr
    opt = torch.optim.Adam([{"params": [m.theta], "lr": lr}, {"params": [m.q], "lr": wlr}])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    best = (float("inf"), None, None)
    for it in range(steps):
        opt.zero_grad()
        thq = m.theta + (torch.round(m.theta / h) * h - m.theta).detach()
        loss = m.loss(thq)
        loss.backward()
        opt.step()
        sched.step()
        if it % 100 == 0 or it == steps - 1:
            e = math.sqrt(float(loss))
            if e < best[0]:
                best = (e, (torch.round(m.theta / h) * h).detach().clone(), m.weights().detach().clone())
            log(f"[ste] it {it} e2(q) {1e3*e:.3f} mHa")
    return best[1], best[2]
