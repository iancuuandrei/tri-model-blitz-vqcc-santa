# SPDX-License-Identifier: Apache-2.0
"""Adapted from Jake D'Amico's imodel. All inputs use exact normalization."""
import numpy as np
MAX_X=3133452
SPECIAL={}
def norm_root(x):
    """k, n, Q, delta for an array of x (the family's reference recurrences)."""
    n = x.astype(np.int64).copy()
    k = np.zeros(len(x), dtype=np.int64)
    for _ in range(11):
        sh = n < (1 << 20)
        n = np.where(sh, n << 2, n)
        k += sh
    npr = n >> 6
    rem = ((npr >> 14) & 3) - 1
    q = np.ones_like(n)
    for j in range(6, -1, -1):
        pair = (npr >> (2 * j)) & 3
        rem = np.where(rem < 0, 4 * rem + pair + 4 * q + 3, 4 * rem + pair - 4 * q - 1)
        q = 2 * q + (rem >= 0)
    delta = n - (8 * q + 4) ** 2
    for xx, (qq, dl) in SPECIAL.items():
        i = np.nonzero(x == xx)[0]
        if len(i):
            q[i] = qq
            delta[i] = dl
    return k, n, q, delta


def _wrap(v, bits):
    """two's complement on `bits` bits"""
    m = 1 << bits
    v = v & (m - 1)
    return np.where(v >= (m >> 1), v - m, v)


