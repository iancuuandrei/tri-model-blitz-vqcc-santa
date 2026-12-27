# Copyright 2026 chem_wave7_opus55_green_rawfcidump authors
# SPDX-License-Identifier: Apache-2.0
"""Stage 1c: SOS-aware continuous refinement of the positive-cone factorization.

Pure error_2 training leaves factorizations whose best tight offsets cannot close the SOS gap
(min over s>=1 of E_gap stays above the floor).  Here the over-centring factors s_rc = 1 + z_rc^2
(W_rc = -s_rc t_rc) are trained jointly with (u, w):

    loss = 1/4 e2^2 + mu_g (E_gap - target)^2 + mu_p pos(h1'),
    E_gap = const + 2 neg(h1') + 1/2 sum W^2,  h1' = h - sum W X,  t_rc = sum_b w_bc,

so the copies move to where the gap closes with little positive spectrum (lambda_eff^2 =
E_gap (-const + 2 pos) for the tight structure).
"""
from __future__ import annotations

import math
import time

import numpy as np
import torch

from common import E_GAP_FLOOR, N
from cont import ConeModel, e2_exact_np
from fit import E2Loss


class SOSModel(torch.nn.Module):
    def __init__(self, core, ref, u, w, s0=1.45):
        super().__init__()
        self.cone = ConeModel(core, u, w)
        self.core = core
        R, B, C = w.shape
        self.z = torch.nn.Parameter(torch.full((R, C), math.sqrt(s0 - 1.0), device=core.dev, dtype=torch.float32))
        self.h = torch.tensor(ref["h"], device=core.dev, dtype=torch.float32)
        self.const = float(ref["const"])

    def terms(self):
        u, w = self.cone.uw()
        X = self.core.xmat(self.core.pack(u), w)  # P, RC
        e2sq = E2Loss.apply(X, self.core.G32)
        Xm = self.core.unpack(X)  # RC,N,N
        t = w.sum(1).reshape(-1)  # RC
        s = 1.0 + (self.z * self.z).reshape(-1)
        W = -s * t
        h1p = self.h - torch.einsum("k,kpq->pq", W, Xm)
        h1p = 0.5 * (h1p + h1p.T)
        lam = torch.linalg.eigvalsh(h1p.double()).float()
        tau = getattr(self, "tau", 0.0)
        if tau > 0:
            pos = (tau * torch.nn.functional.softplus(lam / tau)).sum()
        else:
            pos = torch.relu(lam).sum()
        neg = pos - lam.sum()
        Eg = self.const + 2 * neg + 0.5 * (W * W).sum()
        return e2sq, Eg, pos, neg, W

    def offsets(self):
        with torch.no_grad():
            _, w = self.cone.uw()
            t = w.sum(1)
            s = 1.0 + self.z * self.z
            return (-s * t).double().cpu().numpy()


def sos_refine(core, ref, u, w, stages=((1e-1, 3e-6), (1.0, 3e-6), (10.0, 3e-6), (100.0, 3e-6)),
               iters=1500, chunk=500, target=E_GAP_FLOOR + 5e-4, s0=1.45, log=print, z0=None, tau=0.0):
    m = SOSModel(core, ref, u, w, s0)
    m.tau = tau
    if z0 is not None:
        m.z.data = torch.as_tensor(z0, device=core.dev, dtype=torch.float32)
    t0 = time.time()
    for mu_g, mu_p in stages:
        done = 0
        while done < iters:
            n = min(chunk, iters - done)
            m.cone.rescale()
            params = [m.cone.z, m.z]
            opt = torch.optim.LBFGS(params, lr=1.0, max_iter=n, history_size=20, tolerance_grad=1e-15,
                                    tolerance_change=1e-20, line_search_fn="strong_wolfe")

            def closure():
                opt.zero_grad()
                e2sq, Eg, pos, neg, W = m.terms()
                loss = 0.25 * e2sq + mu_g * (Eg - target) ** 2 + mu_p * pos
                loss.backward()
                return loss

            opt.step(closure)
            done += n
            m.tau, keep = 0.0, m.tau
            with torch.no_grad():
                e2sq, Eg, pos, neg, W = m.terms()
            m.tau = keep
            leff = math.sqrt(max(float(Eg), 0) * (-m.const + 2 * float(pos)))
            log(f"[sos-train] mu_g {mu_g:g} mu_p {mu_p:g} {done}/{iters}: e2 {1e3*math.sqrt(float(e2sq)):.4f} mHa "
                f"E_gap {float(Eg):.5f} pos {float(pos):.4f} lambda_eff~{leff:.4f} ({time.time()-t0:.0f}s)")
    u2, w2 = m.cone.export()
    return u2, w2, m.offsets(), m.z.detach().cpu().numpy()


def sos_adam(core, ref, u, w, z0, steps=4000, lr=2e-3, mu_g=100.0, mu_p=1e-4, tau=2e-3,
             target=E_GAP_FLOOR + 5e-4, log=print, report=500):
    """Adam variant (robust to the spectral kinks): smoothed positive spectrum, exact gap penalty."""
    m = SOSModel(core, ref, u, w)
    m.z.data = torch.as_tensor(z0, device=core.dev, dtype=torch.float32)
    m.cone.rescale()
    m.tau = tau
    opt = torch.optim.Adam([m.cone.z, m.z], lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    t0 = time.time()
    for it in range(steps):
        opt.zero_grad()
        e2sq, Eg, pos, neg, W = m.terms()
        loss = 0.25 * e2sq + mu_g * (Eg - target) ** 2 + mu_p * pos
        loss.backward()
        opt.step()
        sched.step()
        if (it + 1) % report == 0:
            m.tau = 0.0
            with torch.no_grad():
                e2sq, Eg, pos, neg, W = m.terms()
            m.tau = tau
            leff = math.sqrt(max(float(Eg), 0) * (-m.const + 2 * float(pos)))
            log(f"[sos-adam] {it+1}/{steps}: e2 {1e3*math.sqrt(float(e2sq)):.4f} mHa E_gap {float(Eg):.5f} "
                f"pos {float(pos):.4f} lambda_eff~{leff:.4f} ({time.time()-t0:.0f}s)")
    u2, w2 = m.cone.export()
    return u2, w2, m.offsets(), m.z.detach().cpu().numpy()
