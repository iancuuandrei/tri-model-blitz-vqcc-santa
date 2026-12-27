# Copyright 2026 The claude_opus55_femoco_brot7_45x authors.
# SPDX-License-Identifier: Apache-2.0
"""Finite-difference check of the DF-THC objective gradient, and loss == error_2^2."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

import femoco_core as fc  # noqa: E402
from dfthc_fit import DFTHCObjective  # noqa: E402


def test_gradient():
    ctx = fc.Ctx()
    rng = np.random.default_rng(0)
    R, B, C = 2, 3, 2
    U = rng.normal(size=(R, B, 76))
    w = rng.normal(size=(R, B, C)) * 0.5
    obj = DFTHCObjective(ctx, R, B, C)
    x = obj.pack(U, w)
    f, g = obj(x)
    Un = U / np.linalg.norm(U, axis=2, keepdims=True)
    e2 = ctx.error2_direct(ctx.xpk(Un, w))
    assert abs(f - e2 ** 2) < 1e-8 * max(1, f), (f, e2 ** 2)
    for _ in range(12):
        i = rng.integers(len(x))
        h = 1e-6
        xp, xm = x.copy(), x.copy()
        xp[i] += h
        xm[i] -= h
        fd = (obj(xp)[0] - obj(xm)[0]) / (2 * h)
        assert abs(fd - g[i]) < 1e-5 * max(1.0, abs(fd)), (i, fd, g[i])
    print("gradient OK")


if __name__ == "__main__":
    test_gradient()
