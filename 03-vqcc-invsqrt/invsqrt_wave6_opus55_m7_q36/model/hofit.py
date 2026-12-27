# SPDX-License-Identifier: Apache-2.0
"""HO table fitting for the m = 7 delta/d chain (own code).

pat = 2 Z + f (19 bits) from DIV2; A = 2 P_mid = 2^19 - 1 - 2 pat; N_reg = A + T(pat),
T(pat) = c0 + sum_S w_S chi_S(pat) with integer w_S (fq = 0), chi_S = parity of the pattern bits in S.
Register layout for the circuit: N-bit c (c = 0..20); pattern bit b sits at N-bit b + 1.
Block rule (in-place, carries cleaned inside each block): an addend bit at column c in block [lo, hi] must have
all its controls at N-bits > hi.  Blocks: [0, 7], [8, 15], [16, 20].
"""
from __future__ import annotations

import numpy as np

import chain7 as C
import howalsh as H

BLOCKS = [(0, 7), (8, 15), (16, 20)]


def chain_pats(F1, rules1, F2, rules2, mkrule):
    x = C.xs_all(); n, k = C.norm(x); Q, d, delta = C.root(n)
    S1 = C.nr_div(delta << F1, d, [t + F1 for t in range(5, -13, -1)], mkrule(rules1))
    V = C.div2_dividend(S1)
    S2 = C.nr_div(V << F2, d, [t - 8 + F2 for t in range(17, -1, -1)], mkrule(rules2))
    Z = np.zeros(len(x), np.int64)
    for s in S2[:-1]:
        Z = 2 * Z + s.astype(np.int64)
    pat = 2 * Z + S2[-1].astype(np.int64)
    A = C.mid_value2(S2)
    assert np.array_equal(A, (1 << 19) - 1 - 2 * pat)
    return dict(x=x, n=n, k=k, d=d, delta=delta, pat=pat, A=A)


def block_of(col):
    for i, (lo, hi) in enumerate(BLOCKS):
        if lo <= col <= hi:
            return i
    raise ValueError(col)


def term_ok(S, w):
    """all bits of |w| respect the block rule for the term's controls (pattern bits in S at N-bits b + 1)."""
    bits = [b for b in range(19) if (int(S) >> b) & 1]
    cmin = min(bits) + 1
    v = abs(int(w))
    col = 0
    while v:
        if v & 1:
            hi = BLOCKS[block_of(col)][1]
            if cmin <= hi:
                return False
        v >>= 1
        col += 1
    return True


def parity_table(S, pat):
    return H._parity(pat & int(S))


def fit(pat_reach, target_fn=None, thr=0.5, extra_terms=(), mode='round'):
    """Walsh fit on all 2^19 patterns of the ideal C(P_mid(pat)); keep |w| >= thr, round to integers;
    offset c0 chosen to centre the error on the reachable patterns. Returns dict."""
    T = H.table_ideal() if target_fn is None else target_fn(np.arange(1 << 19))
    c0, w = H.chi_coeffs(T)
    idx = np.nonzero(np.abs(w) >= thr)[0]
    idx = list(idx[np.argsort(-np.abs(w[idx]))]) + [s for s in extra_terms if s not in idx]
    terms = []
    for S in idx:
        q = int(np.round(w[S]))
        if q == 0:
            continue
        terms.append((int(S), q))
    return finish(terms, c0, T, pat_reach)


def finish(terms, c0, T, pat_reach):
    allp = np.arange(1 << 19, dtype=np.int64)
    acc = np.zeros(1 << 19, np.int64)
    for S, q in terms:
        acc += q * H._parity(allp & S)
    err_r = (acc[pat_reach] + c0) - T[pat_reach]
    off = -(err_r.max() + err_r.min()) / 2
    K = int(np.floor(c0 + off + 0.5))
    tab = acc + K
    e = tab[pat_reach] - T[pat_reach]
    nbits = sum(bin(abs(q)).count('1') for S, q in terms)
    ok = all(term_ok(S, q) for S, q in terms)
    return dict(terms=terms, K=K, table=tab, err=(float(e.min()), float(e.max())), nbits=nbits, nterms=len(terms),
                block_ok=ok)
