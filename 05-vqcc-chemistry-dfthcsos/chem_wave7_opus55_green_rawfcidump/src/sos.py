# Copyright 2026 chem_wave7_opus55_green_rawfcidump authors
# SPDX-License-Identifier: Apache-2.0
"""Identity offsets W (SOS structure) for fixed two-body copies.

With non-negative weights (t_rc = sum_b w_bc = Tr X_rc >= 0) and over-centred offsets
W_rc = -s_rc t_rc, s_rc >= 1, the verifier's formulas give exactly
    Lambda_2 = 1/4 sum W^2,  E_gap = const + 2 neg(h1') + 1/2 sum W^2,
    lambda_eff^2 = E_gap * (-const + 2 pos(h1')),   h1' = h - sum W X,
so lambda_eff is minimal when E_gap sits on the floor and h1' has no positive spectrum.
We minimize pos(h1') + quadratic penalty on (E_gap - target) over s >= 1, then hit the target gap
exactly with a 1-D solve on a common factor of (s - 1).
"""
from __future__ import annotations

import math

import numpy as np
import torch

from common import E_GAP_FLOOR, N


def copies(u2, w):
    """u2 (R,B,N) unit rows, w (R,B,C) -> X (R,C,N,N) symmetric (lower-triangle convention)."""
    X = np.einsum("rbp,rbq,rbc->rcpq", u2, u2, w, optimize=True)
    return np.tril(X) + np.swapaxes(np.tril(X, k=-1), -1, -2)


def gap_terms(h, X, W, const):
    h1p = h - np.einsum("rc,rcpq->pq", W, X)
    lam = np.linalg.eigvalsh(h1p)
    neg = float(-lam[lam < 0].sum())
    pos = float(lam[lam > 0].sum())
    Eg = const + 2 * neg + 0.5 * float((W ** 2).sum())
    return Eg, pos, neg, h1p, lam


def fit_offsets(h, X, t, const, target_gap=E_GAP_FLOOR + 2e-6, iters=400, mu=1e3, s0=1.45, log=None,
                device="cuda"):
    dev = torch.device(device)
    ht = torch.tensor(h, device=dev, dtype=torch.float64)
    Xt = torch.tensor(X, device=dev, dtype=torch.float64)
    tt = torch.tensor(t, device=dev, dtype=torch.float64)
    z = torch.full(t.shape, math.sqrt(max(s0 - 1.0, 1e-6)), device=dev, dtype=torch.float64, requires_grad=True)

    def terms(z):
        s = 1.0 + z * z
        W = -s * tt
        h1p = ht - torch.einsum("rc,rcpq->pq", W, Xt)
        h1p = 0.5 * (h1p + h1p.T)
        lam = torch.linalg.eigvalsh(h1p)
        pos = torch.relu(lam).sum()
        neg = torch.relu(-lam).sum()
        Eg = const + 2 * neg + 0.5 * (W * W).sum()
        return pos, Eg, W

    for rnd in range(4):
        opt = torch.optim.LBFGS([z], lr=1, max_iter=iters, history_size=30, tolerance_grad=1e-14,
                                tolerance_change=1e-18, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            pos, Eg, _ = terms(z)
            loss = pos + mu * (Eg - target_gap) ** 2
            loss.backward()
            return loss

        opt.step(closure)
        mu *= 10
        if log:
            with torch.no_grad():
                pos, Eg, _ = terms(z)
            log(f"[sos] round {rnd}: pos {float(pos):.5f} E_gap {float(Eg):.7f}")
    with torch.no_grad():
        s = (1.0 + z * z).cpu().numpy()
    # exact gap: common factor on (s - 1)
    def gap_of(a):
        W = -(1.0 + a * (s - 1.0)) * t
        return gap_terms(h, X, W, const)[0]
    lo, hi = 0.5, 1.5
    glo, ghi = gap_of(lo) - target_gap, gap_of(hi) - target_gap
    if glo * ghi > 0:
        return -s * t
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        gm = gap_of(mid) - target_gap
        if (gm > 0) == (ghi > 0):
            hi, ghi = mid, gm
        else:
            lo, glo = mid, gm
    a = hi if ghi >= 0 else lo
    return -(1.0 + a * (s - 1.0)) * t
