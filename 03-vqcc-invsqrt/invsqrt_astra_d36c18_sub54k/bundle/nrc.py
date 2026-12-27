# SPDX-License-Identifier: Apache-2.0
"""Adapted from Neon stage_nrc. Same data layout, native operation tape.
The fixed positions in the two norm subroutines share a 36-wire arena.
"""
from __future__ import annotations
from typing import List, Tuple, Sequence
from core import Tape as KMCompiler, ONE, plus

Q_X = list(range(22))
Q_DELTA = list(range(15))
Q_V7 = list(range(15, 22))
Q_CLEAN_NRC = list(range(22, 31))  # 9 clean wires after NORM
Q_F8 = 31
Q_F9 = 32
Q_S3 = [33, 34, 35]  # [k0_s3, k1_s3, k2_s3]


def _and_into_zero_fwd(c, a, b, dst, inv_a=False, inv_b=False):
    if inv_a:c.x(a)
    if inv_b:c.x(b)
    c.and_compute(a,b,dst)
    if inv_b:c.x(b)
    if inv_a:c.x(a)

def _and_erase_hmr(c, a, b, dst, inv_a=False, inv_b=False):
    if inv_a:c.x(a)
    if inv_b:c.x(b)
    c.and_erase(a,b,dst,free=False)
    if inv_b:c.x(b)
    if inv_a:c.x(a)

def _butterfly_lanes_network(L: int, K: int) -> List[Tuple[int, int, List[int]]]:
    """Pruned low-bit-first zero-supported binary butterfly shift network for a lane of L positions
    shifted up by k in 0..K when top k positions are zero (mechanism credit: Syed Asad Ali / FC2 Apache-2.0).
    Returns list of (a, b, terms) where selector(k) = XOR_{j in terms} P[j] (j=0 means const 1).
      L=11, K=10 -> 17 CSWAPs; L=10, K=10 -> 15 CSWAPs
    """
    nst = max(1, K.bit_length())
    raw = []
    for j in range(nst):
        d = 1 << j
        for p in range(L):
            q = p + d
            if (p & d) or q >= L:
                continue
            truth = sum(((((k >> j) & 1) ^ int((p % d) < (k % d))) << k) for k in range(K + 1))
            raw.append([p, q, truth, False])
    for k in range(K + 1):
        st = list(range(L - k)) + [None] * k
        for op in raw:
            if (op[2] >> k) & 1:
                a, b = op[0], op[1]
                if st[a] is not None or st[b] is not None:
                    op[3] = True
                st[a], st[b] = st[b], st[a]
    out: List[Tuple[int, int, List[int]]] = []
    for a, b, truth, live in raw:
        if not live:
            continue
        terms = [j for j in range(K + 1) if ((truth >> j) & 1) ^ (((truth >> (j - 1)) & 1) if j else 0)]
        out.append((a, b, terms))
    return out


_NORM_NET11 = _butterfly_lanes_network(11, 10)  # 17 CSWAPs
_NORM_NET10 = _butterfly_lanes_network(10, 10)  # 15 CSWAPs


def emit_norm_fwd(comp: KMCompiler) -> None:
    t = [None] + list(range(22, 32))  # P[1..10] on q22..q31
    lodd = 32
    tmp = 33  # clean during thermometer & butterfly shift (used as selector `s`)
    k0, k1, k2 = Q_S3

    # 1. Invert X[2..21] so zero-checks are positive ANDs
    for w in range(2, 22):
        comp.x(w)

    # p1free: P[1] = ~x[21] & ~x[20] = 1 ^ (~x[21]) ^ (~x[20]) (0 Toffolis)
    comp.cx(21, t[1]); comp.cx(20, t[1]); comp.x(t[1])

    # odd10 thermometer chain (19 Toffolis total: 18 for j=2..10 + 1 for X[1])
    comp.x(lodd); comp.cx(21, lodd); comp.cx(lodd, 21)
    for j in range(2, 11):
        a, b = 23 - 2 * j, 22 - 2 * j
        comp.and_compute(t[j - 1], a, tmp)      # tmp = P[j-1] & ~x_a
        comp.ccx(tmp, b, t[j])          # P[j] = tmp & ~x_b
        comp.cx(t[j - 1], lodd); comp.cx(tmp, lodd)
        comp.cx(t[j - 1], a); comp.cx(tmp, a)
        comp.cx(t[j], tmp); comp.cx(t[j], t[j - 1])
        comp.x(lodd)
        _and_erase_hmr(comp, t[j - 1], lodd, tmp)
        comp.x(lodd)
        comp.cx(t[j], t[j - 1])
    # Final odd bit X[1] when k == 10 (P[10] == 1):
    comp.x(1); comp.and_compute(t[10], 1, tmp); comp.x(1)
    comp.cx(t[10], lodd); comp.cx(tmp, lodd)
    comp.cx(t[10], 1); comp.cx(tmp, 1)
    comp.x(lodd)
    _and_erase_hmr(comp, t[10], lodd, tmp)
    comp.x(lodd)

    for w in range(2, 22):
        comp.x(w)

    # 2. Pruned low-bit-first butterfly shift: 17 even CSWAPs + 15 odd CSWAPs = 32 CSWAPs
    def _sel(terms: Sequence[int]) -> None:
        for j in terms:
            if j == 0:
                comp.x(tmp)
            else:
                comp.cx(t[j], tmp)

    for a, b, terms in _NORM_NET11:
        _sel(terms); comp.cswap(tmp, 2 * a, 2 * b); _sel(terms)
    for a, b, terms in _NORM_NET10:
        _sel(terms); comp.cswap(tmp, 2 * a + 1, 2 * b + 1); _sel(terms)

    # Move Lodd back onto X[21] (currently |0>) -> frees q32 (lodd = |0>)
    comp.cx(lodd, 21); comp.cx(21, lodd)

    # 3. Extract s3 = (k0_s3, k1_s3, k2_s3) and f9 onto q33, q34, q35, q32 (0 Toffolis)
    for m in range(1, 8):
        comp.cx(t[m], k0)
    for m in (2, 4, 6):
        comp.cx(t[m], k1)
    comp.cx(t[4], k2)
    comp.cx(t[9], Q_F9)

    # 4. Overwrite t[10] (q31) -> f8 = t[8] ^ t[10], then erase ALL t[1..9] (q22..q30) for 0 TOFFOLIS
    comp.cx(t[8], Q_F8)
    comp.cx(Q_F9, t[9])
    comp.cx(Q_F8, t[8])
    _and_erase_hmr(comp, Q_F9, Q_F8, t[8], inv_a=False, inv_b=True)
    comp.cx(k2, t[4])
    comp.cx(k2, t[3]); comp.cx(t[7], t[3])
    comp.cx(t[6], t[5]); comp.cx(t[7], t[5])
    comp.cx(t[2], t[1]); comp.cx(k0, t[1]); comp.cx(t[5], t[1]); comp.cx(t[3], t[1]); comp.cx(t[7], t[1])
    comp.cx(k2, t[2]); comp.cx(k1, t[2]); comp.cx(t[6], t[2])
    _and_erase_hmr(comp, k2, k0, t[5])
    _and_erase_hmr(comp, k1, k0, t[3])
    _and_erase_hmr(comp, t[6], k0, t[7])
    _and_erase_hmr(comp, k2, k1, t[6])


def emit_norm_undo(comp: KMCompiler) -> None:
    k0, k1, k2 = Q_S3
    t = [None] + list(range(22, 32))  # t[1]=q22 .. t[10]=q31
    tmp = 32  # clean |0> once t[9] is copied off Q_F9

    # 1. Exact 5-Toffoli rebuild of ALL t[1..10] on q22..q31
    _and_into_zero_fwd(comp, k2, k1, t[6])
    _and_into_zero_fwd(comp, t[6], k0, t[7])
    _and_into_zero_fwd(comp, k1, k0, t[3])
    _and_into_zero_fwd(comp, k2, k0, t[5])
    comp.cx(k2, t[2]); comp.cx(k1, t[2]); comp.cx(t[6], t[2])
    comp.cx(t[2], t[1]); comp.cx(k0, t[1]); comp.cx(t[5], t[1]); comp.cx(t[3], t[1]); comp.cx(t[7], t[1])
    comp.cx(t[7], t[5]); comp.cx(t[6], t[5])
    comp.cx(t[7], t[3]); comp.cx(k2, t[3])
    comp.cx(k2, t[4])
    _and_into_zero_fwd(comp, Q_F9, Q_F8, t[8], inv_a=False, inv_b=True)
    comp.cx(Q_F8, t[8])
    comp.cx(Q_F9, t[9])
    comp.cx(t[8], Q_F8)  # q31 = t[10]

    # 2. Erase s3 = (k0, k1, k2) and Q_F9 = t[9] RIGHT NOW (0 Tof -> frees tmp = q32 for butterfly selector)
    comp.cx(t[9], Q_F9)
    comp.cx(t[4], k2)
    for m in (2, 4, 6): comp.cx(t[m], k1)
    for m in range(1, 8): comp.cx(t[m], k0)

    # 3. Exact reversed 17-CSWAP butterfly on BOTH even and odd lanes (34 CSWAPs)
    def _sel(terms: Sequence[int]) -> None:
        for j in terms:
            if j == 0:
                comp.x(tmp)
            else:
                comp.cx(t[j], tmp)

    for a, b, terms in reversed(_NORM_NET11):
        _sel(terms)
        comp.cswap(tmp, 2 * a + 1, 2 * b + 1)
        comp.cswap(tmp, 2 * a, 2 * b)
        _sel(terms)

    # 4. Erase t[10] down to t[2] against restored x[0..21] via conditional HMR+CZ (4.5 expected Tof)
    for m in range(10, 1, -1):
        hi = 23 - 2 * m
        lo = 22 - 2 * m
        mt = comp.hmr(t[m])
        comp.x(hi)
        comp.cand_compute(t[m-1],hi,tmp,mt)
        comp.x(lo)
        comp.cz(tmp,lo,mt)
        comp.x(lo)
        comp.cand_erase(t[m-1],hi,tmp,mt)
        comp.x(hi)
    # p1free erase of t[1] = 1 ^ x[21] ^ x[20] (0 Toffolis)
    comp.x(t[1]); comp.cx(20, t[1]); comp.cx(21, t[1])



def emit_nrc(c):
    c.tag('NRC')
    c.alloc(14)
    start=len(c.ops)
    emit_norm_fwd(c)
    c.install(start,lambda:emit_norm_undo(c))
    c.free_(Q_CLEAN_NRC)
    c.cx(20,21)
    c.x(21)
    c.x(20)
    plus(c,[ONE,ONE,None,ONE],list(range(18,22)))
    c.x(21)
    for r in range(2,9):
        ctrl=23-r
        win=list(range(20-2*r,23-r))
        for w in win:c.cx(ctrl,w)
        cp=c.alloc()[0]
        c.xor(cp,ONE,ctrl)
        plus(c,[ONE,cp]+list(range(ctrl,22))+[ONE,None],win)
        c.xor(cp,ONE,ctrl)
        c.free_([cp])
        for w in win:c.cx(ctrl,w)
        if r!=8:c.x(win[-1])
    return Q_S3,Q_DELTA,Q_V7
