# SPDX-License-Identifier: Apache-2.0
"""Exact integer model of the m = 7 delta/d chain for invsqrt (n_p = 10), on every x (own code).

  NORM   n = x 4^k in [2^20, 2^22), k = 0..10
  ROOT   Q = isqrt(n >> 6) in [128, 255] (8 digits, top digit 1), d = 2Q + 1 in [257, 511] (7 variable bits)
  CENTRE delta = n - 16 d^2,  delta in [-32d + 16, 32d + 15]   (15-bit signed)
         1/sqrt(n) = 1/(4d) (1 + v)^(-1/2),  v = delta / (16 d^2),  |v| < 2^-7
  DIV1   D1 ~ delta / d          rows t = 5 .. -12 (18 digits), register LSB 2^-F1, tail rows below
  DIV2   P  ~ -2^21 D1 / d = -2^21 delta / d^2 = -2^25 v       rows t = 17 .. 0 (18 digits)
  HO     N_reg = 2P + C(P),  C = 2^26 [(1+v)^(-1/2) - 1] + 2^25 v  (= 3P^2/2^26 + 5P^3/2^52 + ...)
  MAIN   Y ~ (2^27 + N_reg) / d = 2^29 / sqrt(n)  in [2^18, 2^19]   rows t = 18 .. -7 (26 digits)
  END    phase = 2^k / sqrt(n) = 2^(k-29) Y  (mod 1)

Non-restoring convention everywhere: register R (signed int, units 2^p_min), row with operand D: s = [R < 0],
R <- R - (1 - 2 s) D. Digit value (1 - 2 s) at the row's weight. s = 1 means 'negative / add'.
"""
from __future__ import annotations

import numpy as np

MAX_X = 3133452


def xs_all():
    return np.arange(1, MAX_X + 1, dtype=np.int64)


def norm(x):
    x = np.asarray(x, dtype=np.int64)
    n = x.copy()
    k = np.zeros_like(n)
    for _ in range(11):
        sh = n < (1 << 20)
        n = np.where(sh, n << 2, n)
        k += sh
    assert ((n >= 1 << 20) & (n < 1 << 22)).all()
    return n, k


def isqrt_np(v):
    v = np.asarray(v, dtype=np.int64)
    r = np.floor(np.sqrt(v.astype(np.float64))).astype(np.int64)
    r = np.where(r * r > v, r - 1, r)
    r = np.where((r + 1) * (r + 1) <= v, r + 1, r)
    return r


def root(n):
    Q = isqrt_np(n >> 6)
    assert ((Q >= 128) & (Q <= 255)).all()
    d = 2 * Q + 1
    delta = n - 16 * d * d
    assert ((delta >= -32 * d + 16) & (delta <= 32 * d + 15)).all()
    return Q, d, delta


def round_carry(d, sh):
    """default tail carry: bit sh-1 of d (round d / 2^sh to nearest)."""
    return (d >> (sh - 1)) & 1


def nr_div(R0, d, exps, carry=None, return_R=False):
    """In-place non-restoring division as the circuit does it.
    R0: dividend (int64 array, units = register LSB). exps: row operand exponents (descending): row operand is
    d << e for e >= 0 (exact row) and (d >> -e) + c for e < 0 (tail row, c = carry(e, ctx) or round carry).
    Returns signs [s per row] + [final sign]."""
    R = np.asarray(R0, dtype=np.int64).copy()
    S = []
    ctx = {'d': d, 'S': S}
    for e in exps:
        s = R < 0
        S.append(s)
        if e >= 0:
            D = d << e
        else:
            sh = -e
            ctx['R'] = R
            c = carry(e, ctx) if carry is not None else round_carry(d, sh)
            D = (d >> sh) + c
        R = np.where(s, R + D, R - D)
    S.append(R < 0)
    if return_R:
        return S, R
    return S


def odd_value(S):
    """digits (excluding the final sign) -> sum (1 - 2 s) 2^(row index from bottom), an odd integer."""
    v = np.zeros(len(S[0]), dtype=np.int64)
    for s in S:
        v = 2 * v + (1 - 2 * s.astype(np.int64))
    return v


def mid_value2(S):
    """2 * (odd value) + (1 - 2 s_final): the midpoint estimate in units of half the last digit."""
    return 2 * odd_value(S[:-1]) + (1 - 2 * S[-1].astype(np.int64))


# ------------------------------------------------------------------------------------------------ stages
def div1(delta, d, F1=5, t_hi=5, t_lo=-12, carry=None):
    exps = [t + F1 for t in range(t_hi, t_lo - 1, -1)]
    S = nr_div(delta << F1, d, exps, carry)
    # D1_mid * 2^(1 - t_lo) = mid_value2(S)
    return S


def div2_dividend(S1):
    """V'' = -D1_mid * 2^13 (integer): from the DIV1 digits as the circuit holds them (two's complement register
    with the top digit complemented, the final sign, then a constant 1 LSB)."""
    return -mid_value2(S1)


def div2(V, d, F2=1, t_hi=17, t_lo=0, carry=None):
    exps = [t - 8 + F2 for t in range(t_hi, t_lo - 1, -1)]
    return nr_div(V << F2, d, exps, carry)


def P_from(S2):
    """2 * P_mid (odd integer): P = V 2^8 / d to half-LSB precision."""
    return mid_value2(S2)


def ho_ideal_C(P2, scale_extra=0):
    """C for N_reg = 2P + C, from P2 = 2 P_mid (float, exact series). Returns float C."""
    P = P2.astype(np.float64) / 2.0
    v = -P / 2.0 ** 25
    C = 2.0 ** 27 * ((1.0 + v) ** -0.5 - 1.0) + 2.0 ** 26 * v
    return C


def main_div(N, d, F3=0, t_hi=18, t_lo=-7, carry=None):
    exps = [t + F3 for t in range(t_hi, t_lo - 1, -1)]
    return nr_div(N << F3, d, exps, carry)


def word_from_main(S3, k):
    """S3: MAIN signs for rows t = 18 .. -7 plus the final sign.
    Y_mid2 = 2 Y_mid in units 2^-8 (Y ~ 2^29 / sqrt(n)).  phase = 2^(k-29) Y.
    Returns the integer phase word W (units 2^-36 turn, mod 2^36) of 2^(k-29) * Y_odd(units 2^-7), i.e.
    W = Y_odd * 2^(k) mod 2^36 with Y_odd = odd value of the 26 digits (units 2^-7)."""
    Yodd = odd_value(S3[:-1])          # units 2^-7: Y ~ Yodd 2^-7
    # phase = 2^(k-29) Y = 2^(k-29) Yodd 2^-7 = Yodd 2^(k-36)
    W = (Yodd << k) & ((1 << 36) - 1)
    return W, Yodd


def word_bits(W, nbits=36):
    return np.array([((W >> j) & 1).astype(bool) for j in range(nbits)])


def word_floor(S3, k):
    """floor convention: Yfl = Yodd - s_final (bit 0 = NOT s_final, other bits as Yodd), W = Yfl << k mod 2^36."""
    Yodd = odd_value(S3[:-1])
    Yfl = Yodd - S3[-1].astype(np.int64)
    W = (Yfl << k) & ((1 << 36) - 1)
    return W, Yfl
