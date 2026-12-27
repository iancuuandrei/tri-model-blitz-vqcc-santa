# Copyright 2026 The claude_opus55_femoco_brot7_45x authors.
# SPDX-License-Identifier: Apache-2.0
"""FastObjective == exact objective (full K) and finite-difference gradients (U and theta modes)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

import femoco_core as fc  # noqa: E402
import givens as gv  # noqa: E402
from dfthc_fast import FastObjective  # noqa: E402
from dfthc_fit import DFTHCObjective  # noqa: E402


def fd_check(obj, x, rng, n=10, h=1e-6, tol=2e-5):
    f, g = obj(x)
    for _ in range(n):
        i = rng.integers(len(x))
        xp, xm = x.copy(), x.copy()
        xp[i] += h
        xm[i] -= h
        fd = (obj(xp)[0] - obj(xm)[0]) / (2 * h)
        assert abs(fd - g[i]) < tol * max(1.0, abs(fd)), (i, fd, g[i])
    return f


def test_fast_objective():
    ctx = fc.Ctx()
    rng = np.random.default_rng(1)
    R, B, C = 3, 4, 2
    U = rng.normal(size=(R, B, 76))
    w = rng.normal(size=(R, B, C)) * 0.4
    exact = DFTHCObjective(ctx, R, B, C)
    fast = FastObjective(ctx, R, B, C, K=2926)
    x = exact.pack(U, w)
    fe, ge = exact(x)
    ff, gf = fast(x)
    assert abs(fe - ff) < 1e-8 * max(1, fe), (fe, ff)
    assert np.max(np.abs(ge - gf)) < 1e-7 * max(1, np.max(np.abs(ge))), np.max(np.abs(ge - gf))
    fd_check(fast, x, rng)
    # theta mode with quantization penalty
    edges = fc.load_sample()["tree_edges"]
    Un = U / np.linalg.norm(U, axis=2, keepdims=True)
    th, _ = gv.encode(Un.reshape(-1, 76), edges)
    assert np.allclose(gv.decode(th, edges), Un.reshape(-1, 76), atol=1e-12)
    ft = FastObjective(ctx, R, B, C, K=2926, mode="theta", edges=edges, brot=7, mu=1e-3)
    xt = ft.pack(th, w)
    fd_check(ft, xt, rng)
    print("fast objective OK")


if __name__ == "__main__":
    test_fast_objective()
