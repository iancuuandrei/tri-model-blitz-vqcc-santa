# SPDX-License-Identifier: Apache-2.0
"""Differentiable (PyTorch, float64) version of the official dfthcsos metrics.

Given fixed decoded vectors (one-body rows ``ob`` (N, N) and two-body ``u`` (R, B, N)),
the weights ``w`` (R, B, C) and identity offsets ``W`` (R, C), returns error_1, error_2,
Lambda, E_gap and lambda_eff exactly as ``dfthcsos.scoreinfra.dfthc_math``.
"""
from __future__ import annotations

import numpy as np
import torch
torch.set_num_threads(2)
from scipy.optimize import linear_sum_assignment

from ref import I_IDX, J_IDX, N, PAIR, SCALE, load


class Metric:
    def __init__(self, u, ob, device="cuda", ref=None):
        self.dev = torch.device(device)
        ref = load() if ref is None else ref
        self.G = torch.tensor(ref["G"], device=self.dev, dtype=torch.float64)
        self.h = torch.tensor(ref["h"], device=self.dev, dtype=torch.float64)
        self.const = float(ref["const"])
        self.ii = torch.tensor(I_IDX, device=self.dev)
        self.jj = torch.tensor(J_IDX, device=self.dev)
        self.sc = torch.tensor(SCALE, device=self.dev, dtype=torch.float64)
        self.pair = torch.tensor(PAIR, device=self.dev)
        self.set_vectors(u, ob)

    def set_vectors(self, u, ob):
        u = np.asarray(u, dtype=np.float64)
        u = u / np.linalg.norm(u, axis=-1, keepdims=True)
        ob = np.asarray(ob, dtype=np.float64)
        ob = ob / np.linalg.norm(ob, axis=-1, keepdims=True)
        self.u = torch.tensor(u, device=self.dev)
        self.ob = torch.tensor(ob, device=self.dev)
        self.Pk = self.u[..., self.ii] * self.u[..., self.jj] * self.sc  # R,B,P
        self.R, self.B, _ = u.shape

    def V(self, w):
        R, B, C = w.shape
        return torch.einsum("rbp,rbc->prc", self.Pk, w).reshape(self.Pk.shape[-1], R * C)

    def X(self, V):
        # (P, RC) -> (RC, N, N)
        return (V / self.sc[:, None]).T[:, self.pair]

    def all(self, w, W, assign=None, l1=None, abswB=None):
        """Return dict of torch scalars (differentiable) + the assignment used.

        ``l1`` (R, C) and ``abswB`` (R, C) override ||w_rc||_1 and |w_B| (pass the
        split-variable sums wp+wn, bp+bn so that the L1 kinks are handled exactly).
        """
        R, B, C = w.shape
        V = self.V(w)
        F = V @ V.T - self.G
        e2 = torch.linalg.norm(F)
        Xm = self.X(V)  # RC,N,N
        h1p = self.h - torch.einsum("k,kpq->pq", W.reshape(-1), Xm)
        h1p = 0.5 * (h1p + h1p.T)
        lam, vec = torch.linalg.eigh(h1p)
        if assign is None:
            ov = (self.ob @ vec.detach()).abs().cpu().numpy()
            qi, ii = linear_sum_assignment(-ov)
            assign = np.empty(N, dtype=np.int64)
            assign[qi] = ii
        ml = lam[torch.as_tensor(assign, device=self.dev)]
        h1q = torch.einsum("j,jp,jq->pq", ml, self.ob, self.ob)
        e1 = torch.linalg.norm(h1q - h1p)
        lam1 = lam.abs().sum()
        wB = W + w.sum(dim=1)
        if l1 is None:
            l1 = w.abs().sum(dim=1)
        if abswB is None:
            abswB = wB.abs()
        lam2 = 0.25 * ((l1 + abswB) ** 2).sum()
        Lam = lam1 + lam2
        Eg = self.const + lam.abs().sum() - lam.sum() + 0.5 * (W ** 2).sum()
        leff2 = Eg * (2 * Lam - Eg)
        return dict(e1=e1, e2=e2, Lam=Lam, lam1=lam1, lam2=lam2, Eg=Eg, leff2=leff2, lam=lam), assign
