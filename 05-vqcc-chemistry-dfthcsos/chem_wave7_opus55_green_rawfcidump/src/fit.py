# Copyright 2026 chem_wave7_opus55_green_rawfcidump authors
# SPDX-License-Identifier: Apache-2.0
"""Differentiable e2 loss with a hand-written backward, and weight refits."""
from __future__ import annotations

import torch


class E2Loss(torch.autograd.Function):
    """||X X^T - G||_F^2 with grad 4 (X X^T - G) X (no autograd graph through the 2926^2 product)."""

    @staticmethod
    def forward(ctx, X, G):
        F = torch.addmm(G, X, X.T, beta=-1.0)
        ctx.save_for_backward(F, X)
        return torch.dot(F.reshape(-1), F.reshape(-1))

    @staticmethod
    def backward(ctx, g):
        F, X = ctx.saved_tensors
        return (4.0 * g) * (F @ X), None


def e2sq(core, X):
    G = core.G64 if X.dtype == torch.float64 else core.G32
    return E2Loss.apply(X, G)


def refit_weights(core, Pk, w0, iters=300, nonneg=False, dtype=torch.float32, log=None, tag=""):
    """Minimize e2 over the weights w (R,B,C) with the projectors Pk (R,B,P) fixed (L-BFGS)."""
    Pk = Pk.detach().to(dtype)
    if nonneg:
        q = torch.sqrt(torch.clamp(w0.detach().to(dtype), min=0.0) + 1e-12).clone().requires_grad_(True)
        params = [q]
        wfun = lambda: q * q
    else:
        w = w0.detach().to(dtype).clone().requires_grad_(True)
        params = [w]
        wfun = lambda: w
    opt = torch.optim.LBFGS(params, lr=1.0, max_iter=iters, history_size=50,
                            tolerance_grad=1e-12, tolerance_change=1e-16, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = e2sq(core, core.xmat(Pk, wfun()))
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        w = wfun().detach()
        e = float(torch.sqrt(e2sq(core, core.xmat(Pk.double(), w.double()))))
    if log:
        log(f"[refit{tag}] e2 = {1e3*e:.4f} mHa (nonneg={nonneg})")
    return w, e
