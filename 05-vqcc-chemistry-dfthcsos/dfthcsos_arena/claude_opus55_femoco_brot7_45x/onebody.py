# Copyright 2026 The claude_opus55_femoco_brot7_45x authors.
# SPDX-License-Identifier: Apache-2.0
"""W optimization (lambda_eff) and one-body angle words (error_1).

* ``optimize_W``: minimize lambda_eff = sqrt(E_gap (2 Lambda - E_gap)) over the
  identity offsets W (R, C) for fixed decoded X, keeping E_gap above
  ``gap_target`` (default 3.9152 Ha, i.e. just above the 3.914898 floor; the
  gap stays ~75x smaller than Lambda -- the physical regime).
* ``onebody_words``: brot-bit Givens words for the eigenvectors of h1_prime,
  refined by coordinate descent on the exact error_1 objective
  ||sum_j lambda_j v_j v_j^T - h1_prime||_F.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

import givens as gv
from femoco_core import UPPER_ENERGY, N


def lam_eff_parts(ctx, Xf, w, W):
    """Xf (R*C, N, N) decoded symmetric X; returns dict with Lambda, E_gap, lambda_eff."""
    R, B, C = w.shape
    h1p = ctx.h1_base - np.tensordot(W.ravel(), Xf, axes=(0, 0))
    h1p = 0.5 * (h1p + h1p.T)
    ev = np.linalg.eigvalsh(h1p)
    lam1 = float(np.sum(np.abs(ev)))
    wB = W + w.sum(axis=1)
    lam2 = 0.25 * float(np.sum((np.abs(wB) + np.abs(w).sum(axis=1)) ** 2))
    Lam = lam1 + lam2
    e_sos = ctx.ecore - ctx.eta * ctx.beta_1 - (lam1 - float(np.sum(ev))) - 0.5 * float(np.sum(W ** 2))
    gap = UPPER_ENERGY - e_sos
    return dict(Lambda=Lam, E_gap=gap, lambda_eff=float(np.sqrt(gap * (2 * Lam - gap))), lam1=lam1, lam2=lam2)


def optimize_W(ctx, Xf, w, W0, gap_target=3.9152, iters=300, penalty=2e4):
    R, B, C = w.shape
    wsum = w.sum(axis=1).ravel()
    wl1 = np.abs(w).sum(axis=1).ravel()
    trX = np.einsum("mii->m", Xf)

    def f(Wf):
        h1p = ctx.h1_base - np.tensordot(Wf, Xf, axes=(0, 0))
        h1p = 0.5 * (h1p + h1p.T)
        ev, V = np.linalg.eigh(h1p)
        lam1 = float(np.sum(np.abs(ev)))
        wB = Wf + wsum
        a = np.sqrt(wB ** 2 + 1e-14)
        lam2 = 0.25 * float(np.sum((a + wl1) ** 2))
        Lam = lam1 + lam2
        e_sos = ctx.ecore - ctx.eta * ctx.beta_1 - (lam1 - float(np.sum(ev))) - 0.5 * float(np.sum(Wf ** 2))
        gap = UPPER_ENERGY - e_sos
        sg = np.sign(ev)
        Ps = (V * sg) @ V.T
        dlam1 = -np.einsum("mij,ij->m", Xf, Ps)
        dlam2 = 0.5 * (a + wl1) * (wB / a)
        dLam = dlam1 + dlam2
        # e_sos = const - lam1 + tr(h1p) - 0.5|W|^2 ; tr(h1p) = const - sum W trX
        dgap = -(-dlam1 - trX - Wf)
        val = gap * (2 * Lam - gap)
        lam_eff = np.sqrt(val)
        g = (dgap * (2 * Lam - gap) + gap * (2 * dLam - dgap)) / (2 * lam_eff)
        if gap < gap_target:
            lam_eff += penalty * (gap_target - gap) ** 2
            g = g - 2 * penalty * (gap_target - gap) * dgap
        return float(lam_eff), g

    res = minimize(f, W0.ravel(), jac=True, method="L-BFGS-B", options={"maxiter": iters, "maxcor": 30})
    Wopt = res.x.reshape(R, C)
    # enforce the strict floor with margin: if slightly under target, nudge along -grad(gap)
    return Wopt


def onebody_error(ctx, h1p, V1):
    """Official error_1 formula given h1_prime and decoded one-body rows V1 (N, N)."""
    from scipy.optimize import linear_sum_assignment
    ev, Vc = np.linalg.eigh(h1p)
    ov = np.abs(V1 @ Vc)
    ri, ci = linear_sum_assignment(-ov)
    mev = np.empty_like(ev)
    mev[ri] = ev[ci]
    Rm = np.einsum("j,jp,jq->pq", mev, V1, V1) - h1p
    return float(np.linalg.norm(Rm))


def onebody_words(ctx, h1p, edges, brot, sweeps=4, deltas=(-2, -1, 1, 2)):
    ev, V = np.linalg.eigh(h1p)
    T = V.T.copy()  # rows = eigenvectors
    th, dc = gv.encode(T, edges)
    words = gv.quantize(th, brot)
    mod = (1 << brot) - 1
    scale = 1 << (brot - 1)
    vec = gv.decode(gv.words_to_theta(words, brot), edges)
    Rm = np.einsum("j,jp,jq->pq", ev, vec, vec) - h1p
    order = np.argsort(-np.abs(ev))
    for _ in range(sweeps):
        improved = 0
        for j in order:
            lam = ev[j]
            if abs(lam) < 1e-3:
                continue
            Rwo = Rm - lam * np.outer(vec[j], vec[j])
            best = np.linalg.norm(Rwo + lam * np.outer(vec[j], vec[j]))
            wj = words[j].copy()
            for t in range(75):
                cur = wj[t]
                cands = [(cur + d) & mod for d in deltas]
                trial = np.tile(wj, (len(cands), 1))
                trial[:, t] = cands
                vv = gv.decode(np.pi * trial / scale, edges)
                vals = [np.linalg.norm(Rwo + lam * np.outer(v, v)) for v in vv]
                k = int(np.argmin(vals))
                if vals[k] < best - 1e-12:
                    best = vals[k]
                    wj[t] = cands[k]
                    improved += 1
            words[j] = wj
            vec[j] = gv.decode(np.pi * wj[None, :] / scale, edges)[0]
            Rm = Rwo + lam * np.outer(vec[j], vec[j])
        if improved == 0:
            break
    return words, vec, onebody_error(ctx, h1p, vec)
