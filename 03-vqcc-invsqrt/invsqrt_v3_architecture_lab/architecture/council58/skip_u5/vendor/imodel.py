# SPDX-License-Identifier: Apache-2.0
# Modified for the December 2026 VQCC inverse square root research release.
"""Continued root and odd division, extracted from the model credited in NOTICE."""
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


# ---------------------------------------------------------------------------------- DIV1
F1 = 5      # fractional bits of the root remainder


def div1(Q, delta, rows=17):
    """The root continued. U is the remainder n - c^2 in units of 2^-5 on absolute positions
    -5..14 - j after row j. Row j adds or subtracts T_j = w (2 B_j) + w^2 (1 + 2 s_j), w = 2^(2-j),
    B_j the root's binary digits so far: bit i of Q at position 6 + i - j, the leading 1 at
    13 - j, digit b_i = 1 - s_i at 6 - i - j. Rows 1, 2 are exact; rows 3..5 drop what is under
    the window and take its carry exactly (the digit just under the window); row 6 takes s_6;
    rows 7..15 take digit(-7) if s_j = s_6 else digit(-6); rows 16 and 17 take digit(-6). The wires
    that join the window from below (rows 5, 6, 7) come loaded with the exact remainder bits.
    Returns ({j: s_j}, U)."""
    U = _wrap(delta.astype(np.int64) << F1, 15 + F1)
    s = {1: (U < 0).astype(np.int64)}
    b = {}
    low = {1: 2, 2: 0, 3: 1, 4: 0, 5: -2, 6: -3}

    def digit(pos, j):
        if pos == 13 - j:
            return 1
        i = pos - 6 + j
        if 0 <= i <= 6:
            return (Q >> i) & 1
        i = 6 - j - pos
        if 1 <= i <= j:
            return b[i]
        return 0

    for j in range(1, rows + 1):
        b[j] = 1 - s[j]
        p = low.get(j, -F1)
        T = np.zeros_like(U)
        for pos in range(p, 14 - j):
            T = T + (digit(pos, j) << (pos + F1))
        if j <= 2:
            T = T + ((1 + 2 * s[j]) << (2 * (2 - j) + F1))
            cin = 0
        elif j <= 5:
            cin = digit(p - 1, j)
        elif j == 6:
            cin = s[6]
        elif j <= 15:
            cin = np.where(s[j] == s[6], digit(-7, j), digit(-6, j))
        else:
            cin = digit(-6, j)
        ext = 0
        if j == 5:
            ext = ((1 ^ s[4] ^ s[3]) << (F1 - 1)) + (1 << (F1 - 2))
        elif j == 6:
            ext = (1 ^ s[5] ^ s[4]) << (F1 - 3)
        elif j == 7:
            ext = ((s[6] ^ s[4]) << (F1 - 4)) + (s[6] ^ s[5])
        U = U + ext - (1 - 2 * s[j]) * (T + (cin << (p + F1)))
        U = _wrap(U, 15 - j + F1)
        s[j + 1] = (U < 0).astype(np.int64)
    return s, U


def div2_dividend(s, k):
    """The 18-bit register DIV2 divides: MSB 1 - s1, then s2..s17, LSB s18 ^ [k >= 8] (the record
    keeps the flag k >= 8 on that wire)."""
    v = (1 - s[1]) << 17
    for j in range(2, 18):
        v = v + (s[j] << (18 - j))
    v = v + (s[18] ^ (k >= 8).astype(np.int64))
    return _wrap(v, 18)


def div2(Q, D, rows=18):
    """V (units 2^-1, positions -1..17) starts as the dividend. Row j adds or subtracts d 2^(9-j):
    rows 1..9 exactly; row 10 keeps positions >= 0 and takes carry z_10; row 11 takes the digit at
    -1; rows 12..18 keep positions >= -1 and take digit(-2) if z_j = 1 else digit(-3). The wire at
    -1 joins at row 12 holding z_11 ^ Q_0. Returns ({j: z_j}, V)."""
    V = D.astype(np.int64) << 1
    z = {1: (V < 0).astype(np.int64)}

    def digit(pos, j):
        i = pos - (9 - j)
        if i == 0 or i == 8:
            return 1
        if 1 <= i <= 7:
            return (Q >> (i - 1)) & 1
        return 0

    for j in range(1, rows + 1):
        p = (9 - j) if j <= 9 else (0 if j <= 11 else -1)
        T = np.zeros_like(V)
        for pos in range(p, 19):
            T = T + (digit(pos, j) << (pos + 1))
        if j <= 9:
            cin = 0
        elif j == 10:
            cin = z[j]
        elif j == 11:
            cin = digit(-1, j)
        else:
            cin = np.where(z[j] == 1, digit(p - 1, j), digit(p - 2, j))
        ext = (z[11] ^ (Q & 1)) if j == 12 else 0
        V = V + ext - (1 - 2 * z[j]) * (T + (cin << (p + 1)))
        V = _wrap(V, (18 if j == 1 else 19 - j) + 1)
        z[j + 1] = (V < 0).astype(np.int64)
    return z, V


def quotient(z):
    """(pattern, P): pattern has z_j at bit j - 1 (the index of the HO table); P is the 19-bit quotient."""
    pat = np.zeros(len(z[1]), dtype=np.int64)
    P = -(z[1] << 18)
    for j in range(1, 20):
        pat |= z[j] << (j - 1)
        if j >= 2:
            P = P + ((1 - z[j]) << (19 - j))
    return pat, P
