# SPDX-License-Identifier: Apache-2.0
"""Exact integer lab for VQCC Benchmark I (invsqrt, n_p = 10).

Self-contained (numpy + scipy/HiGHS).  Everything is computed on ALL legal inputs
x = 1..3,133,452 with exact int64/uint64 arithmetic; the only floating point is
(a) the ideal numerator 2^27 c / sqrt(n) (double, |err| < 1e-7 N-LSB) and
(b) the LP relaxation, whose solution is rounded to integers and re-checked exactly.

Conventions (m = number of variable root bits, record: m = 7)
    n = x 4^k in [2^20, 2^22),  Q = floor(sqrt(n) / 2^(10-m)),  d = 2Q+1 (odd),
    c = 2^(9-m) d,  delta = n - c^2,  N = 2^27 c / sqrt(n),  y = 2^m N / d  (26 bits),
    W = y << k  (36-bit phase word, bit j has weight 2^(j-36) turn),  phase = W / 2^36.
"""
from __future__ import annotations

import math
import os
import time

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")          # shared machine: one thread, small commit charge
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

MAX_X = 3133452
HERE = Path(__file__).resolve().parent
CACHE = HERE / "cache"


# --------------------------------------------------------------------------- reference
def load_reference():
    """target (uint64) and tol (int64), exactly as verify_submission_invsqrt.reference_values."""
    CACHE.mkdir(exist_ok=True)
    ft, fo = CACHE / "target_u64.npy", CACHE / "tol_i64.npy"
    if ft.exists() and fo.exists():
        return np.load(ft), np.load(fo)
    num = 1 << 130
    mask = (1 << 64) - 1
    tgt = np.empty(MAX_X, dtype=np.uint64)
    tol = np.empty(MAX_X, dtype=np.int64)
    for i in range(MAX_X):
        r = math.isqrt(num // (i + 1))
        tgt[i] = ((r + 1) >> 1) & mask
        tol[i] = min(r >> 25, 1 << 63)
    np.save(ft, tgt)
    np.save(fo, tol)
    return tgt, tol


def all_x():
    return np.arange(1, MAX_X + 1, dtype=np.int64)


# --------------------------------------------------------------------------- front end
def normalize(x):
    """k (0..10) and n = x 4^k in [2^20, 2^22)."""
    n = x.astype(np.int64).copy()
    k = np.zeros_like(n)
    for _ in range(10):
        lo = n < (1 << 20)
        n = np.where(lo, n << 2, n)
        k += lo
    assert np.all((n >= 1 << 20) & (n < 1 << 22))
    return k, n


def root_centre(n, m):
    """d = 2Q+1 (m+2 bits, odd), c = 2^(9-m) d, delta = n - c^2."""
    sh = 20 - 2 * m
    a = n >> sh
    q = np.floor(np.sqrt(a.astype(np.float64))).astype(np.int64)
    q = np.where(q * q > a, q - 1, q)
    q = np.where((q + 1) * (q + 1) <= a, q + 1, q)
    assert np.all((q * q <= a) & ((q + 1) * (q + 1) > a))
    d = 2 * q + 1
    c = d << (9 - m)
    return d, c, n - c * c


def ideal_numerator(n, c):
    """N_real = 2^27 c / sqrt(n) as float64 (exact to ~1e-8 N-LSB)."""
    return (c.astype(np.float64) * float(1 << 27)) / np.sqrt(n.astype(np.float64))


# --------------------------------------------------------------------------- MAIN division
def tail_carry(rule, j, s, ref, d):
    """Carry-in bit of tail row j (the record's one-AND rules, docs/invsqrt/model.md 3.5)."""
    b1 = (d >> (j - 1)) & 1            # operand digit just below the window: digit(-1)
    b2 = (d >> max(0, j - 2)) & 1      # digit(-2)
    if rule == "plain":
        return b1
    if j == 1:
        return s
    if j == 2:
        return 1 - s
    if j in (3, 4):
        return np.where(s == ref, b2, b1)
    if j == 5:
        return b1 | (s ^ ref ^ b2)
    return b1


def main_div(N, d, m, rule="v30", return_low=False):
    """Non-restoring division 2^m N / d: 26 rows, 26-bit binary quotient y.

    Rows t = 25-m .. 0 are exact; tail rows j = 1..m (t = -j) use the operand d >> j plus
    a one-bit carry-in rule, on a window that loses its top wire every row (two's complement wrap).
    Returns y (and, if return_low, the list of signs, the per-row low operand (T+c) and the final
    register R so that the two lowest physical wires can be audited).
    """
    R = N.astype(np.int64).copy()
    y = np.zeros_like(R)
    top = 25 - m
    signs, ops = [], []
    for t in range(top, -1, -1):
        s = (R < 0).astype(np.int64)
        R = R - (1 - 2 * s) * (d << t)
        y = (y << 1) | (R >= 0)
        if return_low:
            signs.append(s)
            ops.append(((d << t) & 3) if t < 2 else np.zeros_like(d))
    assert np.all((R >= -d) & (R <= d)), "exact rows: R in [-d, d] violated"
    ref = None
    for j in range(1, m + 1):
        s = (R < 0).astype(np.int64)
        if j == 2:
            ref = s
        c = tail_carry(rule, j, s, ref, d)
        op = (d >> j) + c
        R = R - (1 - 2 * s) * op
        lim = 1 << (m + 2 - j)
        R = ((R + lim) & (2 * lim - 1)) - lim
        y = (y << 1) | (R >= 0)
        if return_low:
            signs.append(s)
            ops.append(op & 3)
    if return_low:
        return y, signs, ops, R
    return y


# --------------------------------------------------------------------------- LP over angles
def c_rot(n_rot, margin_units):
    """Verifier charge of n_rot rotations, in Toffoli equivalents (without direct T gates)."""
    if margin_units <= 0:
        return float("inf")
    eps = math.pi * margin_units / 2.0**64 / n_rot
    return n_rot * (0.56 * math.log2(1 / eps) + 5.3) / 4


class AngleLP:
    """Max-margin fit of real angles on the bits of a 36-bit word W (phase = W / 2^36 turn).

    bits 33..35 are Clifford+T (exact weights); bits lo..32 get free real angles
    (lo = 0: 33 rotations, lo = 1: 32 rotations).  Optional free global bias.
    Full-domain cutting planes; the returned margin is the exact integer margin of the
    rounded integer angles over ALL inputs (units of 2^-64 turn).
    Memory: ~6 arrays of 25 MB (no bit matrix is stored)."""

    def __init__(self, target, tol):
        self.target = target
        self.tol = tol.astype(np.float64)       # exact: tol <= 2^40 < 2^53

    @staticmethod
    def _apply(acc, W, lo, coef):
        """acc += sum_j coef[j] * bit_(lo+j)(W), in place."""
        for j, cj in enumerate(coef):
            if cj != 0:
                np.add(acc, cj, out=acc, where=(W & (1 << (lo + j))) != 0)

    def solve(self, W, n_rot=33, bias=False, verbose=False, max_iter=80):
        lo = 33 - n_rot
        nb = n_rot
        nv = nb + (1 if bias else 0)
        n = len(W)
        diff = (((W >> lo) << lo).astype(np.uint64) << np.uint64(28))
        diff -= self.target
        diff = diff.view(np.int64)                           # exact, units 2^-64 turn
        r = diff.astype(np.float64)
        np.abs(r, out=r)
        np.subtract(self.tol, r, out=r)                      # dyadic slack
        act = set(np.argpartition(r, 6000)[:6000].tolist())
        act.update(range(0, n, max(1, n // 1500)))
        act.update(range(0, 300))
        scale = 1e8
        sol = np.zeros(nv)
        t_lp = None
        for it in range(max_iter):
            idx = np.fromiter(sorted(act), dtype=np.int64)
            Wa = W[idx]
            B = np.empty((len(idx), nv + 1))
            for j in range(nb):
                B[:, j] = (Wa >> (lo + j)) & 1
            if bias:
                B[:, nb] = 1.0
            B[:, nv] = 1.0
            dd = diff[idx] / scale
            tt = self.tol[idx] / scale
            A = np.vstack([B, B])
            A[len(idx):, :nv] *= -1.0
            b = np.concatenate([tt - dd, tt + dd])
            cobj = np.zeros(nv + 1)
            cobj[-1] = -1.0
            res = linprog(cobj, A_ub=A, b_ub=b, bounds=[(None, None)] * (nv + 1), method="highs")
            del A, B
            if not res.success:
                raise RuntimeError(res.message)
            sol = res.x[:nv] * scale
            t_lp = res.x[-1] * scale
            r[:] = diff
            self._apply(r, W, lo, sol[:nb])
            if bias:
                r += sol[nb]
            np.abs(r, out=r)
            np.subtract(self.tol, r, out=r)                  # slack
            viol = np.flatnonzero(r < t_lp - 0.5)
            if verbose:
                print(f"    it {it}: act {len(idx)}  t_lp {t_lp:,.0f}  min slack {r.min():,.0f}  viol {len(viol)}", flush=True)
            if len(viol) == 0:
                break
            worst = viol[np.argsort(r[viol])[:8000]]
            act.update(worst.tolist())
        # exact integer re-check of the rounded solution
        ai = np.rint(sol).astype(np.int64)
        tot = diff                                           # reuse (int64, exact)
        self._apply(tot, W, lo, [int(v) for v in ai[:nb]])
        if bias:
            tot += ai[nb]
        np.abs(tot, out=tot)
        r[:] = tot
        ratio = float(np.max(r / np.maximum(self.tol, 1.0)))
        np.subtract(self.tol, r, out=r)
        i = int(np.argmin(r))
        marg = int(r[i])
        return dict(n_rot=n_rot, bias=bool(bias), margin=marg, x_min=i + 1,
                    lp_bound=float(t_lp), worst_ratio=ratio, c_rot=c_rot(n_rot, marg))


def word(y, k):
    """Phase word W = y << k (zeros below the shifted quotient)."""
    return y.astype(np.int64) << k


def fmt(r):
    return (f"{r['n_rot']} rot{' +bias' if r['bias'] else ''}: margin {r['margin']:>13,}  "
            f"C_rot {r['c_rot']:8.3f}  worst |err|/tol {r['worst_ratio']:.4f} (x_min {r['x_min']})")


if __name__ == "__main__":
    t0 = time.time()
    tgt, tol = load_reference()
    print("reference ready", time.time() - t0, "tol(max_x) =", int(tol[-1]))
