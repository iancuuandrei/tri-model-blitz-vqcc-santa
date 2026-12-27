# SPDX-License-Identifier: Apache-2.0
"""A 35-wire endpoint assembled from astra's 36-wire pieces (Apache-2.0, clean room).

Width ledger (entry: 23 field + 7 divisor + 3 scale flags = 33 live):
  +1  rebuild the dropped top digit ~y21 (bm35.restore_digits)                         34
  +1  z = y22 (program w23 from v6..v2, y21)                                            35
  -1  retire v2 by measurement (it is rebuilt at exit from v0, v1, y18..y24)            34
  +1  w = y23 (program w24 from v6..v3, z); v6 becomes y24 in place                     35
  -3  retire v3, v4, v5 (astra's programs q18..q20 rebuild them)                        32
  +1  scale class bit g (decoders re-synthesised without v2)                            33
  +2  the 26-slot streaming ring's constant slot and token wire (endpoint.ring)        35
The exit undoes these in reverse order. z is measured into c.owed[14], which the head's rebuild of its row-14
sign pays (that sign is ~y22); w is uncomputed with its 2-AND program.
"""
import os
import sys
from functools import lru_cache

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'base_astra'))
sys.path.insert(0, HERE)

from core import ONE  # noqa: E402
from program import via, program  # noqa: E402
from scale import CODE, and3, unand3  # noqa: E402
from rare import cols, synth, cheby  # noqa: E402
from numeric import frontend, main  # noqa: E402
from h1 import correction  # noqa: E402
from endpoint import ring  # noqa: E402
import covers  # noqa: E402
from logic import plain  # noqa: E402


@lru_cache(None)
def specs35():
    """astra's scale decoders (scale.specs) with the divisor bit v2 removed from the endpoint signal set."""
    x = np.arange(1, 256, dtype=np.int64)
    k, q, P = frontend(x)
    a = np.array(CODE)[k - 7]
    P ^= a
    v = q - 128
    u = 2 * P + correction()[(P >> 7) + 2048]
    y, r = main(q, u)
    post = cols(y, 25) + cols(v, 2) + cols(r, 2)
    U = (k >= 8) & (k != 9)
    V = (k >= 8) & (k != 10)
    r1 = synth(post, (k >= 8).astype(int))
    r2 = [synth([w[:63] for w in post], f[:63].astype(int)) for f in (U, V)]
    return r1, r2


def project(c, signals, p):
    t = c.alloc()[0]
    cheby(c, signals, t, p)
    return t


def drop(c, signals, p, t):
    b = c.hmr(t)
    c.free_([t])
    cheby(c, signals, None, p, phase=b)


def unscale35(c, F, word, v, rest):
    """scale.unscale with signals word + v0, v1 + rest."""
    signals = word + v[:2] + rest
    g = c.alloc()[0]
    p1, p2 = specs35()

    def recover():
        e = and3(c, F)
        tmp = project(c, signals, p1)
        c.ccx(e, tmp, g)
        drop(c, signals, p1, tmp)
        unand3(c, F, e)
        c.cx(g, F[2])
        for t, p in zip(F[:2], p2):
            h = project(c, signals, p)
            c.ccx(g, h, t)
            drop(c, signals, p, h)

    def repeat():
        for t, p in zip(F[:2], p2):
            h = project(c, signals, p)
            c.ccx(g, h, t)
            drop(c, signals, p, h)
        c.cx(g, F[2])
        m = c.hmr(g)
        c.free_([g])
        e = and3(c, F)
        tmp = project(c, signals, p1)
        c.cz(tmp, e, m)
        drop(c, signals, p1, tmp)
        unand3(c, F, e)

    recover()
    return F + [g], repeat


@lru_cache(None)
def v2_spec():
    """v2 as a function of (v1, y18..y24) on every legal x (191 patterns): an ESOP cover, cached."""
    import json
    cache = os.path.join(HERE, '..', 'analysis', 'cover_v2.json')
    if os.path.exists(cache):
        return json.load(open(cache))
    D = np.load(os.path.join(HERE, '..', 'analysis', 'bm_word.npz'))
    y, v = D['y'], D['v'].astype(np.int64)
    X = [(v >> 1) & 1] + [(y >> j) & 1 for j in range(18, 25)]
    t = (v >> 2) & 1
    spec = covers.cover([a.astype(np.int64) for a in X], t.astype(np.int64), trial=2)
    spec = dict(price=int(spec['price']), polarity=int(spec['polarity']),
                terms=[list(map(int, a)) for a in spec['terms']])
    json.dump(spec, open(cache, 'w'))
    return spec


def mcx(c, controls, target, dirty):
    n = len(controls)
    if n == 1:
        c.cx(controls[0], target)
        return
    if n == 2:
        c.ccx(controls[0], controls[1], target)
        return
    if c.free:
        a, b, *rest = controls
        t = c.and_compute(a, b)
        mcx(c, [t] + rest, target, dirty)
        c.and_erase(a, b, t)
        return
    assert len(dirty) >= n - 2 and not set(dirty) & set(controls + [target])
    for _ in range(2):
        for i in range(n - 1, 1, -1):
            c.ccx(controls[i], dirty[i - 2], target if i == n - 1 else dirty[i - 1])
        c.ccx(controls[0], controls[1], dirty[0])
        for i in range(2, n - 1):
            c.ccx(controls[i], dirty[i - 2], dirty[i - 1])


def emit_v2(c, target, v, word, dirty):
    spec = v2_spec()
    signals = [v[1]] + [word[j] for j in range(18, 25)]
    p = spec['polarity']
    neg = [x for i, x in enumerate(signals) if p >> i & 1]
    c.flip(neg)
    plain(c, target, signals, [t for t in spec['terms'] if len(t) <= 2])
    for m in spec['terms']:
        if len(m) > 2:
            mcx(c, [signals[i] for i in m], target, list(dirty))
    c.flip(neg)


def recode35(c, v, reg):
    c.flip(reg[2:])
    word = list(reg[2:])                    # y0 .. y21 (y21 rebuilt on reg[23])
    M = v[::-1]
    z = c.alloc()[0]
    via(c, M[:5] + [word[-1]], z, program("w23"), reg[:2])      # z = y22
    m2 = c.hmr(v[2])
    c.free_([v[2]])
    w = c.alloc()[0]
    via(c, M[:4] + [z], w, program("w24"), reg[:2])             # w = y23
    c.ccx(M[1], w, M[0])
    c.x(M[0])                                                   # v6 -> y24
    word = word + [z, w, M[0]]
    marks = []
    for q in v[3:6]:
        marks.append(c.hmr(q))
        c.free_([q])

    def restore(dirty):
        bits = {f"w{j + 1}": x for j, x in enumerate(word)}
        bits.update({f"q{15 + j}": x for j, x in enumerate(v)})
        c.reclaim([v[2]])
        emit_v2(c, v[2], v, word, dirty)
        c.z(v[2], m2)
        for j, q in enumerate(v[3:6]):
            c.reclaim([q])
            prog = program(f"q{18 + j}")
            via(c, [bits[x] for x in prog["inputs"]], q, prog, reg[:2])
            c.z(q, marks[j])
        c.x(M[0])
        c.ccx(M[1], w, M[0])
        via(c, M[:4] + [z], w, program("w24"), reg[:2])         # w back to 0
        c.free_([w])
        c.ops.append(("HMR", z, c.owed[14]))
        c.free_([z])
        c.flip(reg[2:])

    return word, restore


def endpoint35(c, F, v, reg, coeff):
    word, restore = recode35(c, v, reg)
    flags, close = unscale35(c, F, word, v, reg[:2])
    ring(c, flags, word, coeff, reg[:2])
    close()
    restore(reg[:2] + list(F))


if __name__ == '__main__':
    r1, r2 = specs35()
    print('scale decoders without v2:', [len(r1[0]), len(r1[1])], [[len(a), len(b)] for a, b in r2])
    s = v2_spec()
    print('v2 cover price', s['price'], 'terms', len(s['terms']))
