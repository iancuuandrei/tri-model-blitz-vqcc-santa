# SPDX-License-Identifier: Apache-2.0
"""Discrete projected angular descent and copy-space rank selection."""

import time
import numpy as np
from model import (
    get_reference,
    load_sample,
    decode,
    energy,
    N,
    D,
    projectors,
    factors,
    unpack,
    approx_error,
    HERE,
)


def gauged(u, tree, bits):
    """Choose the subtree orientation so that each angle lies in [-pi/2, pi/2)."""
    v = u.astype(float).reshape(-1, N).copy()
    words = np.empty((len(v), N - 1), dtype=np.int64)
    for k in reversed(range(N - 1)):
        a, b = tree[k]
        x, y = v[:, a], v[:, b]
        sign = np.where(x < 0.0, -1.0, 1.0)
        w = np.rint((2 ** (bits - 1) / np.pi) * np.arctan2(y * sign, x * sign)).astype(np.int64)
        end = w == (1 << (bits - 2))
        sign[end] *= -1
        w[end] *= -1
        words[:, k] = w
        v[:, a] = sign * np.hypot(x, y)
    return words


def angular_pullback(words, tree, bits, u, grad):
    """Gradient wrt integer words, and diagonal of J^T J, at the decoded rows."""
    scale = np.pi / (1 << (bits - 1))
    v = u.reshape(-1, N).copy()
    g = grad.copy()
    jac, diag = np.empty_like(words, dtype=float), np.empty_like(words, dtype=float)
    for k in reversed(range(N - 1)):
        a, b = tree[k]
        c = np.cos(scale * words[:, k])
        s = np.sin(scale * words[:, k])
        jac[:, k] = (g[:, b] * v[:, a] - g[:, a] * v[:, b]) * scale
        diag[:, k] = (np.square(v[:, a]) + np.square(v[:, b])) * (scale**2)
        v[:, a] = c * v[:, a] + s * v[:, b]
        g[:, a] = c * g[:, a] + s * g[:, b]
    return jac, diag


def angular_descent(t, u, w, tree, bits, iters=12, save=None, initial=None, random_seed=9):
    # For projector a_i = pack(u_i u_i^T), b_i = sum_j (w w^T)_ij a_j and residual F,
    # d||F||^2 = 4 sum_i <d a_i, F b_i>. Angular metric is diagonal for a tree.
    rng = np.random.default_rng(random_seed)
    start = time.time()
    words = gauged(u, tree, bits) if initial is None else initial.copy()
    s = 1 << (bits - 2)
    prev = words.copy()
    best = np.inf
    ndim = len(D)
    stats = []
    x0 = factors(u, w)
    f0 = x0.T @ x0 - t
    del x0
    for step in range(iters + 1):
        dec = decode(words, tree, bits).reshape(u.shape)
        a = projectors(dec)
        x = w.swapaxes(1, 2) @ a
        xx = x.reshape(-1, ndim)
        f = xx.T @ xx - t
        err = float(np.linalg.norm(f))
        print(f"step={step} eps2={err:.10f} elapsed={time.time() - start:.2f} s", flush=True)
        stats.append(err)
        if err < best:
            best = err
            prev = words.copy()
            if save:
                np.savez(save, words=prev, tree=tree, w=w, bits=bits, eps2=err)
        else:
            words = prev.copy()
            if step >= iters or (step > 1 and stats[-2] >= stats[-3]):
                break
            continue
        if step == iters:
            break
        b = (w @ x).reshape(-1, ndim)
        bnorm = np.sum(b * b, axis=1)
        grad = b @ (f - f0)
        # 1/8 the squared-error gradient. For a metric-orthogonal infinitesimal
        # direction of unit length in u, the main quadratic coefficient is ||b||^2/2.
        v = dec.reshape(-1, N)
        g = np.empty_like(v)
        for k in range(0, len(v), 256):
            sl = slice(k, k + 256)
            g[sl] = (unpack(grad[sl]) @ v[sl, :, None])[:, :, 0]
        jac, diag = angular_pullback(words, tree, bits, v, g)
        point = -jac / (np.maximum(diag, 1e-10) * bnorm[:, None])
        # Drop weak updates in correlated directions; resample the small launch set.
        bound = np.clip(point, -1.0, 1.0)
        changes = np.rint(bound).astype(int)
        accept = rng.random(words.shape) < (0.046 if step < 5 else 0.05)
        changes *= accept
        words = np.clip(words + changes, -s, s - 1)
        print("moves", np.count_nonzero(changes), flush=True)
    return prev, stats


def eigensystem(u, w):
    # x x^T can be contracted from dot products of the unit orbitals.
    g = np.square(u @ u.swapaxes(1, 2))
    eig, r = np.linalg.eigh(w.swapaxes(1, 2) @ g @ w)
    return eig[:, ::-1], r[:, :, ::-1]


def shrink(u, w, h, c, align=True):
    ev, rotation = eigensystem(u, w)
    o = rotation[:, :, :c]
    v = np.concatenate([w, h[:, None, :]], axis=1)
    if align:
        # Match the leading subspace to the original high-weight columns by
        # orthogonal Procrustes. An arbitrary eigenbasis inflates the L1 cost.
        wt = np.linalg.norm(v, ord=1, axis=1)
        idx = np.argsort(-wt, axis=1)[:, :c]
        keeper = np.take_along_axis(v, idx[:, None, :], axis=2)
        reduced = v @ o
        left, _, rt = np.linalg.svd(reduced.swapaxes(1, 2) @ keeper, full_matrices=False)
        o = o @ (left @ rt)
    v = v @ o
    return v[:, :-1], v[:, -1]


def screen():
    t, h0, g0 = get_reference()
    u, w, h, tree = load_sample()
    for bits in (11, 10):
        words, stats = angular_descent(t, u, w, tree, bits, 20, HERE / f"runs/angle{bits}.npz")
        v = decode(words, tree, bits).reshape(u.shape)
        for c in (60, 36, 32, 30):
            ww, hh = shrink(v, w, h, c) if c < 60 else (w, h)
            print(
                "after", bits, c, approx_error(t, v, ww), energy(h0, g0, v, ww, hh)[:2], flush=True
            )


if __name__ == "__main__":
    screen()
