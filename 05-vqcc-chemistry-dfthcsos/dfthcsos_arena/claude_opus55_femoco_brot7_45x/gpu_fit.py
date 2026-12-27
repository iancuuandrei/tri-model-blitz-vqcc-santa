# Copyright 2026 The claude_opus55_femoco_brot7_45x authors.
# SPDX-License-Identifier: Apache-2.0
"""GPU (PyTorch) DF-THC fitting: continuous and quantization-aware.

Loss (FP32 on GPU, explicit residual so there is no catastrophic
cancellation):   E = Xpk^T Xpk - H,  L = ||E||_F^2  (= error_2^2).
Exact FP64 re-evaluation (``exact_error2``) is used for every reported number.

Parametrizations
* "U":     raw vectors, normalized in the forward pass;
* "theta": Givens angles on a fixed tree (official decode), optional periodic
           quantization penalty  mu * sum sin^2(2^(b-1) theta) / 4^(b-1).
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class Target:
    def __init__(self, dtype=torch.float32):
        d = np.load(HERE / "ref_cache.npz")
        self.H64 = torch.tensor(d["H2_mat"], dtype=torch.float64, device=DEV)
        self.H = self.H64.to(dtype)
        self.rows = torch.tensor(d["rows"], device=DEV)
        self.cols = torch.tensor(d["cols"], device=DEV)
        self.sc64 = torch.tensor(d["scale_pair"], dtype=torch.float64, device=DEV)
        self.sc = self.sc64.to(dtype)
        self.dtype = dtype

    def xpk(self, U, w, sc=None):
        sc = self.sc if sc is None else sc
        Phi = U[..., self.rows] * U[..., self.cols] * sc
        X = torch.einsum("rbc,rbp->rcp", w, Phi)
        return X.reshape(-1, X.shape[-1])

    def loss(self, U, w):
        X = self.xpk(U, w)
        E = X.T @ X - self.H
        return (E * E).sum()

    @torch.no_grad()
    def exact_error2(self, U, w):
        U64 = U.detach().to(torch.float64)
        U64 = U64 / U64.norm(dim=-1, keepdim=True)
        X = self.xpk(U64, w.detach().to(torch.float64), self.sc64)
        E = X.T @ X - self.H64
        return float(torch.sqrt((E * E).sum()))


def decode_torch(theta, edges):
    """theta (M, 75) -> unit vectors (M, 76), official Givens convention."""
    M = theta.shape[0]
    cols = [torch.zeros(M, dtype=theta.dtype, device=theta.device) for _ in range(76)]
    cols[0] = torch.ones(M, dtype=theta.dtype, device=theta.device)
    cs, sn = torch.cos(theta), torch.sin(theta)
    for t, (p, c) in enumerate(edges):
        vp, vc = cols[p], cols[c]
        cols[p] = cs[:, t] * vp - sn[:, t] * vc
        cols[c] = sn[:, t] * vp + cs[:, t] * vc
    return torch.stack(cols, dim=1)


def fit_U(tgt, U0, w0, iters=2000, lr=1.0, history=20, log_every=200, label="", time_limit=None,
          checkpoint=None):
    U = torch.tensor(U0, dtype=tgt.dtype, device=DEV, requires_grad=True)
    w = torch.tensor(w0, dtype=tgt.dtype, device=DEV, requires_grad=True)
    opt = torch.optim.LBFGS([U, w], lr=lr, max_iter=50, history_size=history,
                            line_search_fn="strong_wolfe", tolerance_grad=1e-12, tolerance_change=1e-16)
    t0 = time.time()

    def closure():
        opt.zero_grad()
        Un = U / U.norm(dim=-1, keepdim=True)
        L = tgt.loss(Un, w)
        L.backward()
        return L

    n_outer = max(1, iters // 50)
    best = (math.inf, None, None)
    for k in range(n_outer):
        opt.step(closure)
        if (k + 1) % max(1, log_every // 50) == 0 or k == n_outer - 1:
            with torch.no_grad():
                Un = U / U.norm(dim=-1, keepdim=True)
            e2 = tgt.exact_error2(Un, w)
            if e2 < best[0]:
                best = (e2, Un.detach().cpu().numpy().astype(np.float64), w.detach().cpu().numpy().astype(np.float64))
                if checkpoint is not None:
                    checkpoint(*best)
            print(f"  [{label}] outer {k + 1}/{n_outer}: error_2 = {1e3 * e2:.3f} mHa ({time.time() - t0:.0f}s)", flush=True)
            if time_limit and time.time() - t0 > time_limit:
                break
    return best
