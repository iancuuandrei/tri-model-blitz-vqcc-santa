# SPDX-License-Identifier: Apache-2.0
# Modified for the December 2026 VQCC inverse square root research release.
"""Arithmetic oracle, independent of the reversible emitter."""

import numpy as np
from pathlib import Path
from math import isqrt
import sys
from vendor import imodel as M

ROOT = Path(__file__).resolve().parent
M.SPECIAL = {}


def reference(x):
    rs = [isqrt((1 << 130) // int(i)) for i in x]
    return np.array([((i + 1) >> 1) & ((1 << 64) - 1) for i in rs], np.uint64), np.array(
        [i >> 25 for i in rs], np.int64
    )


def frontend(x):
    k, n, q, dr = M.norm_root(x)
    s, r = M.div1(q, dr)
    D = M.div2_dividend(s, k * 0)
    z, _ = M.div2(q, D)
    pat, P = M.quotient(z)
    return k, q, P


def main(q, u, mux_stop=3):
    # The fourth step also uses the nearest discarded divisor bit.
    d = 2 * q + 1
    # Fold all exact prefix steps into a Euclidean quotient and signed residue.
    v = (1 << 27) + u
    h = v // (2 * d)
    v = v - (2 * h + 1) * d
    y = 2 * h + (v >= 0)
    for i in range(1, 8):
        s = (v < 0).astype(np.int64)
        if i == 2:
            ref = s
        a = (d >> (i - 1)) & 1
        b = (d >> max(0, i - 2)) & 1
        c = (
            s
            if i == 1
            else 1 - s
            if i == 2
            else np.where(s == ref, b, a)
            if i <= mux_stop
            else a
            if i <= 6
            else (d >> 7) & 1
        )
        p = int(i == 7)
        v -= (1 - 2 * s) * (((d >> (i + p)) + c) << p)
        v = M._wrap(v, 10 - i)
        y = y * 2 + (v >= 0)
    return y, v
