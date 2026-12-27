# SPDX-License-Identifier: Apache-2.0
"""Exact integer model of the m = 6 delta/d root-and-divide chain for invsqrt (n_p = 10), on every x.

  n = x 4^k in [2^20, 2^22)              NORM
  q = isqrt(n >> 8) in [64, 127]          ROOT (7 digits, top digit always 1: 6 variable bits)
  d = 2q + 1 in [129, 255], c0 = 8d       CENTRE: delta = n - c0^2 = n - 64 d^2, 16-bit signed
  eps = delta / c0^2, |eps| < 2^-6
  theta = 2^k / sqrt(n) = 2^(k-30) N / d,  N = 2^27 (1 + eps)^(-1/2)
  DIV1:  q1 ~ delta 2^F1 / d        DIV2:  q2 ~ q1 2^F2 / d ~ delta 2^(F1+F2) / d^2
  P = -2^20 delta / d^2 = -2^26 eps      (F1 + F2 = 20: P = -q2)
  HO:    N_reg = P + C(P),  C = 3/8 P^2/2^25 + 5/16 P^3/2^51 + 35/128 P^4/2^77
  MAIN:  Y = (2^27 + N_reg) 2^6 / d  ~ 2^36 / sqrt(n) in (2^25, 2^26]
  word:  W = Y 2^k mod 2^36, phase = W / 2^36 turn

Non-restoring division convention (used by every stage): register R (signed), row t: s = [R < 0];
R <- R - (1 - 2s) d 2^t. Digits s_t (1 = negative = add). Quotient sum (1-2s_t) 2^t.
"""
import numpy as np

MAX_X = 3133452


def norm(x):
    x = np.asarray(x, dtype=np.int64)
    k = np.zeros_like(x)
    n = x.copy()
    for sh, kk in ((16, 8), (8, 4), (4, 2), (2, 1)):
        f = n < (1 << (22 - sh))
        n = np.where(f, n << sh, n)
        k += np.where(f, kk, 0)
    assert ((n >= 1 << 20) & (n < 1 << 22)).all()
    return n, k


def isqrt_np(v):
    r = np.floor(np.sqrt(v.astype(np.float64))).astype(np.int64)
    r = np.where(r * r > v, r - 1, r)
    r = np.where((r + 1) * (r + 1) <= v, r + 1, r)
    return r


def root(n):
    q = isqrt_np(n >> 8)
    assert ((q >= 64) & (q <= 127)).all()
    d = 2 * q + 1
    delta = n - 64 * d * d
    return q, d, delta


def nr_div(R0, d, t_hi, t_lo):
    """Exact non-restoring division of R0 by d, rows t = t_hi .. t_lo. Returns (signs [t_hi..t_lo], final R).
    signs[i] = [R < 0] before row t_hi - i. Quotient = sum (1 - 2 s) 2^t."""
    R = R0.astype(np.int64).copy()
    S = []
    for t in range(t_hi, t_lo - 1, -1):
        s = R < 0
        S.append(s)
        dt = d << t if t >= 0 else None
        if t >= 0:
            R = np.where(s, R + dt, R - dt)
        else:
            raise ValueError('use scaled dividend for negative t')
    return S, R


def quot_from_signs(S, t_lo):
    """sum (1 - 2 s_t) 2^(t - t_lo) for signs listed from t_hi down to t_lo (integer, odd)."""
    v = np.zeros(len(S[0]), dtype=np.int64)
    for s in S:
        v = 2 * v + (1 - 2 * s.astype(np.int64))
    return v


def word_bits(W, nbits=36):
    return np.array([((W >> j) & 1).astype(bool) for j in range(nbits)])
