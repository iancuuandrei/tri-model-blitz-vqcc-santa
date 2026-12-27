# SPDX-License-Identifier: Apache-2.0
"""HO circuit model (own code): parity-term table split by landing column, two ripple passes, hidden carries.

Register A = 2P (20-bit two's complement, positions 0..19); pattern bits (DIV2 digits) at positions p >= 2
(z_t at t+2), f at 1 (or dropped). C_q = K + sum_S w_S chi_S, every w_S >= 0 after complementing negative terms;
each term bit (weight 2^col) is an addend in column col. Columns < 0 are fraction columns (carry only).
pass 1: columns lo..split-1 (A bits + term bits) -> carry c_split ; sums written at positions >= first_target
pass 2: columns split..11 + c_split -> carry e into position 12, folded into positions 12..19.
Slots: positions below first_target receive hidden carries instead of sums.
"""
from __future__ import annotations

import numpy as np

import howalsh as H


def term_bits(c0, w, terms, fq):
    """quantise to 2^-fq; complement negative coefficients. Returns list of (col, S, comp) and the constant
    (integer, units 2^-fq)."""
    q = 1 << fq
    const = int(round(c0 * q))
    out = []
    for S in terms:
        v = int(round(w[S] * q))
        if v == 0:
            continue
        comp = 0
        if v < 0:
            v = -v
            comp = 1
            const -= v
        b = 0
        while v:
            if v & 1:
                out.append((b - fq, int(S), comp))
            v >>= 1
            b += 1
    return out, const


def evaluate(pat, A, bits, const, fq, split=7, first_target=2, slot_order=('e', 'c'), top=12):
    """pat: pattern ints (for parities), A: register value (int64, 20-bit two's complement as unsigned ok).
    Returns N_reg' (int64, 20-bit unsigned), e, c."""
    n = len(pat)
    # column sums of term bits (+ constant bits), in integer units of each column
    colsum = {}
    for col, S, comp in bits:
        chi = H._parity(pat & S)
        if comp:
            chi = 1 - chi
        colsum[col] = colsum.get(col, 0) + chi
    lo = -fq
    # constant bits (two's complement mod 2^(top+fq))
    cm = const % (1 << (top + fq))
    for b in range(top + fq):
        if (cm >> b) & 1:
            col = b - fq
            colsum[col] = colsum.get(col, 0) + np.ones(n, np.int64)
    Au = A & ((1 << 20) - 1)
    # pass 1: value of columns lo..split-1 with A's bits (A bits only at columns >= 0)
    v1 = np.zeros(n, np.int64)
    for col in range(lo, split):
        x = colsum.get(col, 0)
        if col >= 0:
            x = x + ((Au >> col) & 1)
        v1 = v1 + x * (1 << (col - lo))
    c = v1 >> (split - lo)
    low_sum = v1 & ((1 << (split - lo)) - 1)          # bits for columns lo..split-1
    v2 = c.copy()
    for col in range(split, top):
        x = colsum.get(col, 0) + ((Au >> col) & 1)
        v2 = v2 + x * (1 << (col - split))
    e = v2 >> (top - split)
    mid_sum = v2 & ((1 << (top - split)) - 1)
    topv = ((Au >> top) + e) & ((1 << (20 - top)) - 1)
    N = (topv << top) | (mid_sum << split)
    # low positions: targets >= first_target get the sums; slots below get hidden carries
    for col in range(max(first_target, 0), split):
        N = N | (((low_sum >> (col - lo)) & 1) << col)
    hid = {'e': e, 'c': c}
    for i, nm in enumerate(slot_order):
        if i < first_target:
            N = N | (hid[nm] << i)
    return N, e, c
