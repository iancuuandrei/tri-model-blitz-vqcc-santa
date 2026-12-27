# SPDX-License-Identifier: Apache-2.0
"""Wave-7 Stage 2: exact all-x rotation LP for m = 6 word models (own code; LP helper from the opus55 newgen lane).

Word convention: Y ~ 2^36 / sqrt(n) in (2^25, 2^26];  W = Y 2^k mod 2^36;  phase = W / 2^36 turn.
Fine rotations act on bits 0..32 (33 rotations) or 1..32 (32 rotations, bit 0 dropped); bits 33..35 are
Clifford + T (exact).  The LP re-solves the fine angles (minimax over every x, exact integer validation).

Models:
  ideal      Y = round(2^36/sqrt(n))
  main26     N = round(2^27/(1+u)) exact, MAIN rows t = 19 .. -6 exact non-restoring, Y = midpoint quotient
  mainT      N as above, MAIN exact rows t >= pmin, tail rows t < pmin with truncated operand + round carry
  noisyN     main26 with N perturbed by a deterministic +-e LSB pattern (HO / DIV2 error budget probe)
Usage: python lp_m6.py MODEL [args]  (prints margin, worst ratio, rotation charge)
"""
import math
import sys
import time

import numpy as np

sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
import m6  # noqa: E402
from ref import TWO64, charge, reference, word_lp  # noqa: E402


def word_from_Y(Y, k):
    W = (Y << k) & ((1 << 36) - 1)
    return np.array([((W >> j) & 1).astype(bool) for j in range(36)])


def solve(Y, k, nrot=33, tag=''):
    target, tol = reference()
    B = word_from_Y(Y, k)
    const = np.zeros(len(Y), np.uint64)
    for j in (33, 34, 35):
        const[B[j]] += np.uint64(1 << (64 - 36 + j))
    lo = 33 - nrot
    if lo > 0:      # dropped low rotations: those bits get a fixed nominal angle folded into const? no: they vanish
        pass
    bits = B[lo:33]
    ang0 = [1 << (28 + j) for j in range(lo, 33)]
    t0 = time.time()
    ang, marg, wr, wx = word_lp(bits, const, target, tol, ang0)
    c, eps = charge(nrot, marg) if marg > 0 else (float('inf'), 0)
    print(f'{tag} nrot={nrot}: margin {marg:,} worst {wr:.5f} at x={wx} charge {c:.3f} ({time.time() - t0:.0f}s)',
          flush=True)
    return marg, c


def main_rows(N, d, t_hi=19, t_lo=-6, pmin=None):
    """Non-restoring MAIN rows on R0 = N (units 2^0).  Exact for t >= max(pmin, t_lo) (pmin None: all exact,
    dividend scaled by 2^-t_lo).  Tail rows t < pmin: operand (d >> (pmin - t)) + round carry, register in
    units 2^pmin.  Returns the odd quotient sum (1-2 s_t) 2^(t - t_lo) and the final sign."""
    if pmin is None or pmin <= t_lo:
        sc = -t_lo
        R = N.astype(np.int64) << sc
        q = np.zeros(len(N), np.int64)
        for t in range(t_hi, t_lo - 1, -1):
            s = R < 0
            Dt = d << (t + sc)
            R = np.where(s, R + Dt, R - Dt)
            q = 2 * q + np.where(s, -1, 1)
        return q, R < 0
    # truncated tail: register in units 2^pmin (pmin may be negative: scale N)
    sc = -pmin if pmin < 0 else 0
    R = (N.astype(np.int64) << sc) if pmin < 0 else (N.astype(np.int64) >> pmin)
    q = np.zeros(len(N), np.int64)
    for t in range(t_hi, t_lo - 1, -1):
        s = R < 0
        if t >= pmin:
            Dt = d << (t - pmin)
        else:
            sh = pmin - t
            Dt = (d >> sh) + ((d >> (sh - 1)) & 1)
        R = np.where(s, R + Dt, R - Dt)
        q = 2 * q + np.where(s, -1, 1)
    return q, R < 0


def Y_from_q(q, sfin):
    """Non-restoring digits +-1: N 2^6 = d q + R_final; floor(N 2^6 / d) = q - [R_final < 0]."""
    return q - sfin.astype(np.int64)


def main():
    model = sys.argv[1]
    C = m6.chain()
    n, k, d = C['n'], C['k'], C['d']
    if model == 'ideal':
        un, inv = np.unique(n, return_inverse=True)
        f2 = np.array([math.isqrt((1 << 74) // int(v)) for v in un], dtype=np.int64)
        Y = ((f2 + 1) >> 1)[inv]
        for nr in (33, 32):
            solve(Y, k, nr, 'ideal round(2^36/sqrt n)')
        return
    N = np.minimum(m6.ideal_N(n, d), (1 << 27) + (1 << 20) - 1)   # perfect-square boundary: -1 LSB on 15 x
    if model == 'main26':
        q, sf = main_rows(N, d)
        # q is the odd quotient centred: value = sum (1-2s) 2^(t+6) over t=19..-6 -> Y ~ q/2 + bias; add offset so
        # that Y ~ 2^6 N / d.  Calibrate the offset exactly against floor(2^6 N / d).
        Yex = (N << 6) // d
        Y = Y_from_q(q, sf)
        print('main26: |Y - floor(2^6N/d)| max', int(np.abs(Y - Yex).max()))
        for nr in (33, 32):
            solve(Y, k, nr, 'main26 exact rows 19..-6')
        return
    if model == 'mainT':
        pmin = int(sys.argv[2])
        q, sf = main_rows(N, d, pmin=pmin)
        Yex = (N << 6) // d
        Y = Y_from_q(q, sf)
        dev = Y - Yex
        print(f'mainT pmin={pmin}: Y - floor in [{int(dev.min())}, {int(dev.max())}]')
        for nr in (33, 32):
            solve(Y, k, nr, f'mainT pmin={pmin}')
        return
    if model == 'noisyN':
        e = int(sys.argv[2])
        rng = np.random.default_rng(7)
        N2 = N + rng.integers(-e, e + 1, len(N))
        q, sf = main_rows(N2, d)
        Yex = (N << 6) // d
        Y = Y_from_q(q, sf)
        for nr in (33, 32):
            solve(Y, k, nr, f'noisyN +-{e}')
        return


if __name__ == '__main__':
    main()
