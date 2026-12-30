# SPDX-License-Identifier: Apache-2.0
"""Controlled-swap networks for a zero-filled lane shift, with every switch controlled by a
Boolean function of the shift amount k.

A network is a list of (a, b, fire) with a < b lane positions and fire the classes k in which
the switch exchanges its two slots.  `analyse` replays every class, checks that the lane ends
shifted by k and returns, per switch, the classes in which it is observable (touches an item)
together with the required value.  All other classes are free and are used to choose a
threshold (thermometer) representation of the control.
"""
from __future__ import annotations


def analyse(L: int, K: int, net, lead_removed: bool = False):
    """Return [(a, b, {k: bool})] with the care classes of every switch."""
    care = [dict() for _ in net]
    for k in range(K + 1):
        top = L - k
        st = list(range(top)) + [None] * k
        for i, (a, b, fire) in enumerate(net):
            assert 0 <= a < b < L
            f = k in fire
            if st[a] is not None or st[b] is not None:
                care[i][k] = f
            if f:
                st[a], st[b] = st[b], st[a]
        assert st == [None] * k + list(range(top)), ("lane not shifted", L, K, k, st)
    return [(a, b, c) for (a, b, _), c in zip(net, care)]


def thresholds(K: int, care: dict, tied=()):
    """Thresholds t (0 = constant) whose XOR of [k >= t] meets `care` on every care class.

    `tied` lists pairs (s, t) of thresholds that must be used together or not at all.  Among the
    admissible completions the one with the fewest thresholds is returned; None if none exists.
    """
    free = [k for k in range(K + 1) if k not in care]
    best = None
    for m in range(1 << len(free)):
        g = dict(care)
        for i, k in enumerate(free):
            g[k] = bool(m >> i & 1)
        terms = [t for t in range(K + 1) if g[t] != (g[t - 1] if t else False)]
        if any((s in terms) != (t in terms) for s, t in tied):
            continue
        if best is None or len(terms) < len(best):
            best = terms
    return best


def compile_net(L: int, K: int, net, tied=()):
    """[(a, b, thresholds)] for a verified network; raises if a control cannot be written."""
    out = []
    for a, b, care in analyse(L, K, net):
        terms = thresholds(K, care, tied)
        if terms is None:
            raise ValueError(("control not representable", a, b, care))
        out.append((a, b, terms))
    for k in range(K + 1):
        st = list(range(L - k)) + [None] * k
        for a, b, terms in out:
            if sum(1 for t in terms if k >= t) & 1:
                st[a], st[b] = st[b], st[a]
        assert st == [None] * k + list(range(L - k))
    return out


def butterfly(L: int, K: int):
    """The low-bit-first inverse butterfly as a (a, b, fire) network (reference construction)."""
    nst = max(1, K.bit_length())
    net = []
    for j in range(nst):
        d = 1 << j
        for p in range(L):
            q = p + d
            if (p & d) == 0 and q < L:
                fire = {k for k in range(K + 1) if ((k >> j) & 1) ^ int((p % d) < (k % d))}
                net.append((p, q, fire))
    live = []
    for (a, b, fire), (_, _, care) in zip(net, analyse(L, K, net)):
        if care:
            live.append((a, b, fire))
    return live
