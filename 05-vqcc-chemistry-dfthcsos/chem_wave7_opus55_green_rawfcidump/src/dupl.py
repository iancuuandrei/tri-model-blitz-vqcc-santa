# Copyright 2026 chem_wave7_opus55_green_rawfcidump authors
# SPDX-License-Identifier: Apache-2.0
"""Grid-interpolation pairs: free the least useful directions of each group and spend the slots on
duplicates of the directions whose rounding is most damaging.

A pair (b', b'') of the same direction rounded on opposite sides of the grid, with weights
(1-a) w and a w in every copy, reproduces the continuous projector to first order in the rounding
error (linear interpolation of u u^T between neighbouring grid points)."""
from __future__ import annotations

import numpy as np
import torch

from cont import ConeModel, drop_masks, run_lbfgs, e2_exact_np
from core import encode, amplitudes


def rounding_damage(V, w, edges, brot=7):
    """Per-row proxy: alpha_b * sum_t amp_t^2 dist_t^2 (expected projector damage of nearest rounding)."""
    R, B, N = V.shape
    h = np.pi / (1 << (brot - 1))
    th = encode(V.reshape(-1, N), edges)
    amp = amplitudes(th, edges)
    dist = th - np.round(th / h) * h
    alpha = (w ** 2).sum(2).reshape(-1)
    return (alpha * (amp ** 2 * dist ** 2).sum(1)).reshape(R, B)


def make_pairs(core, V, w, edges, k, relax_iters=2000, log=print):
    R, B, C = w.shape
    db, _ = drop_masks(core, V, w, B - k, C)
    keep_u = np.stack([V[r][~db[r]] for r in range(R)])
    keep_w = np.stack([w[r][~db[r]] for r in range(R)])
    m = ConeModel(core, keep_u, keep_w)
    log(f"[pairs] dropped {k}/group: e2 {1e3*e2_exact_np(core, keep_u, keep_w):.4f} mHa")
    run_lbfgs(m, lambda: 0.25 * m.e2sq(), relax_iters, log=log, tag=f" relax {B-k}")
    u2, w2 = m.export()
    dmg = rounding_damage(u2, w2, edges)
    U = np.zeros((R, B, u2.shape[2]))
    Wn = np.zeros((R, B, C))
    for r in range(R):
        top = np.argsort(-dmg[r])[:k]
        U[r, :B - k] = u2[r]
        Wn[r, :B - k] = w2[r]
        Wn[r, top] *= 0.5
        U[r, B - k:] = u2[r, top]
        Wn[r, B - k:] = w2[r, top] * 0.5
    log(f"[pairs] duplicated {k}/group: e2 {1e3*e2_exact_np(core, U, Wn):.4f} mHa")
    return U, Wn
