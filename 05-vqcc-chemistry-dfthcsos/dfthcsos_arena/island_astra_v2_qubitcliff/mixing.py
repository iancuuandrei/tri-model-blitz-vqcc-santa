# Adapted from island_astra_real_femoco/rotation.py, retaining the exact pair solver.
# SPDX-License-Identifier: Apache-2.0
"""Exact pairwise L1 Jacobi optimization of the copy gauge."""

import numpy as np


def cost(v):
    return float(np.sum(abs(v).sum(-1) ** 2) * 0.25)


def spin(a, b):
    # For columns i,j their cross contribution to the row L1-squared sum
    # is 2 max(|dot(i,j)|, |p cos(2t) + q sin(2t)|). On a fixed-sign
    # interval each term is either constant or concave, so endpoints suffice.
    # Canonicalize individual columns for scoring only, then sweep sign flips.
    sign = np.where(a < 0.0, -1.0, 1.0)
    x = a * sign
    y = b * sign
    plus = y >= 0
    c = np.where(plus, x, -y)
    s = np.where(plus, y, x)
    length = np.hypot(c, s)
    c = np.divide(c, length, out=np.ones_like(c), where=length != 0)
    s = np.divide(s, length, out=np.zeros_like(s), where=length != 0)
    ix = np.argsort(s, axis=1)

    def take(z):
        return np.take_along_axis(z, ix, axis=1)

    cs = take(c)
    sn = take(s)
    ac = x.sum(1, keepdims=True) - 2 * np.cumsum(take(x * (~plus)), axis=1)
    bs = y.sum(1, keepdims=True) - 2 * np.cumsum(take(y * (~plus)), axis=1)
    bc = abs(y).sum(1, keepdims=True) - 2 * np.cumsum(take(y * plus), axis=1)
    ds = (x * np.where(plus, -1.0, 1.0)).sum(1, keepdims=True) + 2 * np.cumsum(
        take(x * plus), axis=1
    )
    scores = (ac * cs + bs * sn) ** 2 + (bc * cs + ds * sn) ** 2
    ij = np.arange(len(a)), np.argmin(scores, axis=1)
    ok = scores[ij] < (abs(a).sum(1) ** 2 + abs(b).sum(1) ** 2) * (1 - 2e-14)
    c = np.where(ok, cs[ij], 1.0)[:, None]
    s = np.where(ok, sn[ij], 0.0)[:, None]
    return a * c + b * s, b * c - a * s


def optimize(w, h, sweeps=6):
    v = np.concatenate((w, h[:, None, :]), axis=1).transpose(0, 2, 1).copy()
    r, c, n = v.shape
    log = [cost(v)]
    rng = np.random.default_rng(3113)
    for _ in range(sweeps):
        order = list(rng.permutation(c + (c % 2)))
        for j in range(len(order) - 1):
            pairs = np.array(
                [(i, k) for i, k in zip(order[: len(order) // 2], order[::-1]) if i < c and k < c]
            )
            i, k = pairs.T
            a, b = spin(v[:, i].reshape(-1, n), v[:, k].reshape(-1, n))
            v[:, i], v[:, k] = a.reshape(r, -1, n), b.reshape(r, -1, n)
            order.insert(1, order.pop())
        log.append(cost(v))
        if log[-2] - log[-1] < 1e-5:
            break
    return v[:, :, :-1].transpose(0, 2, 1), v[:, :, -1], log
