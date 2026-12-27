# SPDX-License-Identifier: Apache-2.0
"""Riemannian orthogonal L1 balancing of the augmented copy matrix."""

import argparse

import numpy as np

from fit import T
from route import read


def loss(a):
    return np.sum(abs(a).sum(1) ** 2, axis=1)


def procrustes(x):
    left, _, right = np.linalg.svd(x, full_matrices=False)
    return left @ right


def whiten(q):
    # Polar step by eigendecomposition, each group independent.
    v, r = np.linalg.eigh(T(q) @ q)
    return (q @ r / np.sqrt(v)[:, None, :]) @ T(r)


def balance(a, rounds=(45, 70, 90)):
    # Smoothed absolute values reduce oscillation near a coefficient zero.
    profile = a
    c = a.shape[-1]
    eye = np.eye(c)
    step = np.full((len(a), 1, 1), 0.01)
    best = a.copy()
    for smooth, steps in zip((0.0007, 0.00009, 0.000012), rounds):
        prev = None
        for k in range(steps):
            mag = np.sqrt(profile * profile + smooth**2)
            grad = (profile / mag) * mag.sum(1, keepdims=True)
            gen = T(profile) @ grad
            gen = gen - T(gen)
            if prev is not None:
                dot = np.sum(gen * prev, axis=(1, 2), keepdims=True)
                step = np.clip(step * np.where(dot > 0, 1.115, 0.55), 1.0e-7, 0.1)
            prev = gen
            trial = profile @ whiten(eye - step * gen)
            improve = loss(trial) < loss(best)
            best[improve] = trial[improve]
            profile = trial
        profile = best.copy()
        print("smooth", smooth, loss(best).sum() / 4, flush=True)
    return best


def tune(src, out):
    d = read(src)
    w = d["W"]
    a = np.concatenate((w, d["H2_I"][:, None, :]), axis=1)
    original = read("eight")
    old = np.concatenate((original["W"], original["H2_I"][:, None, :]), axis=1)
    # Partially undo the SVD gauge using the most important original coordinates.
    idx = np.argsort(-np.sum(abs(old), axis=1), axis=1)[:, : w.shape[-1]]
    corr = abs(d["U"] @ T(original["U"]))
    rows = np.argmax(corr, axis=2)
    ref = np.concatenate(
        (original["W"][np.arange(len(w))[:, None], rows], original["H2_I"][:, None, :]), axis=1
    )
    ref = np.take_along_axis(ref, idx[:, None, :], axis=2)
    cand = a @ procrustes(T(a) @ ref)
    print("initial", loss(a).sum() / 4, "restart", loss(cand).sum() / 4, flush=True)
    # Run both starts with per-group selection.
    b = balance(a)
    new = balance(cand)
    use = loss(new) < loss(b)
    b[use] = new[use]
    np.testing.assert_allclose(b @ T(b), a @ T(a), atol=2.0e-11, rtol=1.0e-10)
    d["W"] = b[:, :-1].copy()
    d["H2_I"] = b[:, -1].copy()
    print("best", loss(b).sum() / 4, "uses restart", use.sum(), flush=True)
    np.savez(out, **d)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("out")
    tune(**vars(ap.parse_args()))
