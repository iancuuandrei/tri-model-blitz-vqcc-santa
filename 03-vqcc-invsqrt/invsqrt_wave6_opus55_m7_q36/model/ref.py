# SPDX-License-Identifier: Apache-2.0
"""Exact reference values of the official invsqrt verifier (target and tolerance in units of 2^-64 turn), cached,
plus an exact all-x minimax LP for the fine rotation angles of a word model.

The reference formula is the verifier's own: r = isqrt(floor(2^130 / x)), target = (r + 1) >> 1 (mod 2^64),
tol = min(r >> 25, 2^63).
"""
import math
import os
from pathlib import Path

import numpy as np

MAX_X = 3133452
TWO64 = 1 << 64
HERE = Path(__file__).resolve().parent
CACHE = HERE.parent / 'analysis' / 'reference.npz'


def reference():
    if CACHE.exists():
        z = np.load(CACHE)
        return z['target'], z['tol']
    xs = range(1, MAX_X + 1)
    num = 1 << 130
    rs = [math.isqrt(num // x) for x in xs]
    target = np.array([((r + 1) >> 1) & (TWO64 - 1) for r in rs], dtype=np.uint64)
    tol = np.array([min(r >> 25, 1 << 63) for r in rs], dtype=np.uint64)
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez(CACHE, target=target, tol=tol)
    return target, tol


def charge(n_rot, margin_units, t_base=1.0):
    """Rotation charge in Toffoli-equivalents: (T + n_rot (0.56 log2(1/eps) + 5.3)) / 4."""
    if margin_units <= 0:
        return float('inf'), 0.0
    eps = math.pi * margin_units / TWO64 / n_rot
    return (t_base + n_rot * (0.56 * math.log2(1 / eps) + 5.3)) / 4, eps


def word_lp(bits, const_units, target, tol, fixed_units=None, max_iter=80, verbose=False, sel=None):
    """Exact minimax LP over every x.

    bits: (J, n) bool, the value of each fine-rotation wire per x; const_units: (n,) uint64, the phase of everything
    else (Clifford/T part, fixed); fixed_units: initial angle guesses (J,) ints (units 2^-64 turn).
    Returns (angles list of ints, margin int, worst ratio, worst x).
    """
    from scipy.optimize import linprog
    J, n = bits.shape
    if sel is None:
        sel = np.arange(n)
    ang0 = np.array(fixed_units, dtype=object)
    rot0 = np.zeros(n, np.uint64)
    for j in range(J):
        rot0[bits[j]] += np.uint64(int(ang0[j]) % TWO64)
    err0 = (const_units + rot0 - target).view(np.int64).astype(np.float64)
    tolf = tol.astype(np.float64)
    A = bits.T  # (n, J) bool
    slack = tolf - np.abs(err0)
    rows = set(np.argsort(slack)[:2000].tolist())
    rng = np.random.default_rng(1)
    rows |= set(rng.choice(n, 2000, replace=False).tolist())
    m = -1e300
    d = np.zeros(J)
    for it in range(max_iter):
        R = np.array(sorted(rows))
        Ar = A[R].astype(np.float64)
        c = np.zeros(J + 1)
        c[-1] = -1.0
        A_ub = np.vstack([np.hstack([Ar, np.ones((len(R), 1))]), np.hstack([-Ar, np.ones((len(R), 1))])])
        scale = 1e9
        b_ub = np.concatenate([tolf[R] - err0[R], tolf[R] + err0[R]]) / scale
        res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=[(None, None)] * (J + 1), method='highs')
        if res.status != 0:
            raise RuntimeError(res.message)
        d = res.x[:J] * scale
        m = res.x[-1] * scale
        e = err0 + A.astype(np.float64) @ d if n < 400000 else err0 + _matvec(A, d)
        viol = np.abs(e) - (tolf - m)
        bad = np.where(viol > 0.5)[0]
        if verbose:
            print(f'  lp iter {it}: rows {len(R)}, margin {m:,.0f}, violated {len(bad)}', flush=True)
        if len(bad) == 0:
            break
        rows |= set(bad[np.argsort(-viol[bad])[:3000]].tolist())
    ang = [(int(ang0[j]) + int(round(d[j]))) % TWO64 for j in range(J)]
    rot = np.zeros(n, np.uint64)
    for j in range(J):
        rot[bits[j]] += np.uint64(ang[j])
    err = (const_units + rot - target).view(np.int64)
    used = np.abs(err).astype(np.uint64)
    marg = int((tol.astype(np.int64) - used.astype(np.int64)).min())
    ratio = used.astype(np.float64) / tolf
    return ang, marg, float(ratio.max()), int(np.argmax(ratio)) + 1


def _matvec(A, d):
    out = np.zeros(A.shape[0])
    for j in range(A.shape[1]):
        out[A[:, j]] += d[j]
    return out
