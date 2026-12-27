# SPDX-License-Identifier: Apache-2.0
"""Higher-order term as an XOR-linear (Walsh) form over the DIV2 register pattern (own code).

DIV2 leaves digits z_t (t = 17..0) and the final sign f; pat = 2 Z + f (19 bits: f at bit 0, z_t at bit t+1),
P_mid = 2^18 - 1/2 - pat, A = 2 P_mid.  N_reg = A + C(P),  C = 2^27 [(1+v)^(-1/2) - 1] + 2^26 v,  v = -P / 2^25.

Any function of pat is a sum of parities: C(pat) = c0 + sum_S w_S chi_S(pat), chi_S = XOR of the bits in S.
The circuit adds the bits of the (quantised) w_S at their positions; a bit of weight 2^e of a term whose
controls sit at register positions >= e + g is safe to add in one LSB -> MSB ripple pass (g >= 1 suffices).
"""
from __future__ import annotations

import numpy as np

NB = 19


def P_of_pat(pat):
    return (1 << 18) - 0.5 - pat.astype(np.float64)


def C_ideal(P):
    v = -P / 2.0 ** 25
    return 2.0 ** 27 * ((1.0 + v) ** -0.5 - 1.0) + 2.0 ** 26 * v


def table_ideal():
    pat = np.arange(1 << NB, dtype=np.int64)
    return C_ideal(P_of_pat(pat))


def walsh(T):
    """T over 2^NB patterns -> W with T = sum_S W[S] (-1)^{popcount(S & pat)}."""
    W = T.astype(np.float64).copy()
    h = 1
    n = len(W)
    while h < n:
        W = W.reshape(-1, 2, h)
        a = W[:, 0, :] + W[:, 1, :]
        b = W[:, 0, :] - W[:, 1, :]
        W = np.stack([a, b], axis=1).reshape(n)
        h *= 2
    return W / n


def chi_coeffs(T):
    """T = c0 + sum_{S != 0} w_S chi_S: returns (c0, w) with w[S] the coefficient of chi_S (w[0] = 0)."""
    Wh = walsh(T)
    w = -2.0 * Wh
    c0 = Wh.sum()
    w[0] = 0.0
    return c0, w


def pos_of_bit(b):
    """register position of pattern bit b (f at position 1, z_t at t + 2)."""
    return b + 1


def term_list(w, thr):
    idx = np.nonzero(np.abs(w) >= thr)[0]
    return idx[np.argsort(-np.abs(w[idx]))]


def build_table(c0, w, terms, fq, offset=0.0, mode='floor'):
    """quantise the selected coefficients to multiples of 2^-fq and evaluate floor(c0' + sum) on all patterns.
    Returns (table int64 over 2^NB, cost dict)."""
    pat = np.arange(1 << NB, dtype=np.int64)
    q = 2.0 ** fq
    wq = np.round(w[terms] * q).astype(np.int64)
    acc = np.zeros(1 << NB, dtype=np.int64)
    for S, c in zip(terms, wq):
        if c == 0:
            continue
        chi = _parity(pat & int(S))
        acc += c * chi
    c0q = int(np.round((c0 + offset) * q))
    tot = acc + c0q
    if mode == 'floor':
        tab = np.floor_divide(tot, int(q))
    else:
        tab = np.floor_divide(tot + int(q) // 2, int(q))
    nbits = int(sum(bin(abs(int(c))).count('1') for c in wq))
    return tab, dict(n_terms=int(np.count_nonzero(wq)), addend_bits=nbits)


def _parity(v):
    v = v.copy()
    out = np.zeros_like(v)
    while True:
        nz = v != 0
        if not nz.any():
            break
        out ^= (v & 1)
        v >>= 1
    return out
