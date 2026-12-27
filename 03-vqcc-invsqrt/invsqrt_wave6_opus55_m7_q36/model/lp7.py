# SPDX-License-Identifier: Apache-2.0
"""LP helpers for the m = 7 chain: word -> exact all-x minimax rotation LP (HiGHS), margin and charge (own code)."""
from __future__ import annotations

import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from ref import reference, charge, TWO64  # noqa: E402
from chain7 import word_bits, MAX_X  # noqa: E402

_REF = None


def ref():
    global _REF
    if _REF is None:
        _REF = reference()
    return _REF


def lp_word(W, n_rot=33, verbose=False, extra_bits=None, max_iter=80, return_angles=False):
    """W: int64 word per x (units 2^-36 turn, mod 2^36). Rotations on bits (33 - n_rot) .. 32 with free angles;
    bits 33..35 exact (T, S, Z). extra_bits: optional list of (name, bool array) extra rotations (features).
    Returns dict(margin, charge, worst_ratio, worst_x, angles)."""
    target, tol = ref()
    B = word_bits(W)
    const = np.zeros(MAX_X, np.uint64)
    for j in (33, 34, 35):
        const[B[j]] += np.uint64(1 << (64 - 36 + j))
    lo = 33 - n_rot
    rows = [B[j] for j in range(lo, 33)]
    ang0 = [1 << (28 + j) for j in range(lo, 33)]
    if extra_bits:
        for nm, b in extra_bits:
            rows.append(np.asarray(b, dtype=bool))
            ang0.append(0)
    bits = np.array(rows)
    ang, marg, wr, wx = _word_lp(bits, const, target, tol, ang0, max_iter=max_iter, verbose=verbose)
    nr = bits.shape[0]
    c, eps = charge(nr, marg)
    out = dict(margin=marg, charge=c, worst_ratio=wr, worst_x=wx, n_rot=nr)
    if return_angles:
        out['angles'] = ang
    return out


def _word_lp(bits, const_units, target, tol, ang0, max_iter=80, verbose=False):
    """cutting-plane minimax LP (dual simplex), exact integer validation on every x."""
    from scipy.optimize import linprog
    J, n = bits.shape
    rot0 = np.zeros(n, np.uint64)
    for j in range(J):
        rot0[bits[j]] += np.uint64(int(ang0[j]) % TWO64)
    err0 = (const_units + rot0 - target).view(np.int64).astype(np.float64)
    tolf = tol.astype(np.float64)
    A = bits.T
    slack = tolf - np.abs(err0)
    rows = set(np.argsort(slack)[:3000].tolist())
    rng = np.random.default_rng(1)
    rows |= set(rng.choice(n, 3000, replace=False).tolist())
    d = np.zeros(J)
    for it in range(max_iter):
        R = np.array(sorted(rows))
        Ar = A[R].astype(np.float64)
        c = np.zeros(J + 1)
        c[-1] = -1.0
        A_ub = np.vstack([np.hstack([Ar, np.ones((len(R), 1))]), np.hstack([-Ar, np.ones((len(R), 1))])])
        scale = 1e9
        b_ub = np.concatenate([tolf[R] - err0[R], tolf[R] + err0[R]]) / scale
        res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=[(None, None)] * (J + 1), method='highs-ds')
        if res.status != 0:
            raise RuntimeError(res.message)
        d = res.x[:J] * scale
        m = res.x[-1] * scale
        e = err0.copy()
        for j in range(J):
            e[bits[j]] += d[j]
        viol = np.abs(e) - (tolf - m)
        bad = np.where(viol > 0.5)[0]
        if verbose:
            print(f'  lp iter {it}: rows {len(R)}, margin {m:,.0f}, violated {len(bad)}', flush=True)
        if len(bad) == 0:
            break
        rows |= set(bad[np.argsort(-viol[bad])[:4000]].tolist())
    ang = [(int(ang0[j]) + int(round(d[j]))) % TWO64 for j in range(J)]
    rot = np.zeros(n, np.uint64)
    for j in range(J):
        rot[bits[j]] += np.uint64(ang[j])
    err = (const_units + rot - target).view(np.int64)
    used = np.abs(err).astype(np.int64)
    marg = int((tol.astype(np.int64) - used).min())
    ratio = used.astype(np.float64) / tolf
    return ang, marg, float(ratio.max()), int(np.argmax(ratio)) + 1
