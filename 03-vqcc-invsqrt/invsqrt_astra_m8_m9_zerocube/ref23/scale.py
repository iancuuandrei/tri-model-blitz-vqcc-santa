# SPDX-License-Identifier: Apache-2.0
"""A two-bit reversible code on the top four scale classes."""

from rare import *

from functools import lru_cache

@lru_cache(None)
def specs(name):
    from modelscale import rare_signals
    from lift import config
    return rare_signals(config(name))

def project(c, signals, p):
    t = c.alloc()[0]
    cheby(c, signals, t, p)
    return t


def drop(c, signals, p, t):
    b = c.hmr(t)
    c.free_([t])
    cheby(c, signals, None, p, phase=b)


def and3(c, F):
    i, j, k = F
    t = c.and_compute(i, j)
    u = c.and_compute(t, k)
    c.and_erase(i, j, t)
    return u


def unand3(c, F, u):
    i, j, k = F
    t = c.and_compute(i, j)
    c.and_erase(t, k, u)
    c.and_erase(i, j, t)


def saturate(c, F, P, v):
    c.tag("FOLD_K")
    a, b, d, g = F
    c.x(a)
    i = c.and_compute(a, g)
    c.x(a)
    c.x(b)
    j = c.and_compute(b, g)
    c.x(b)
    c.cx(i, a)
    c.cx(j, b)
    c.cx(g, d)
    # END discards its high class wire. This earlier cut sees g again
    # during the inverse, so it can also pay END's measurement phase.
    c.scale_debt=c.bit()
    c.install(len(c.ops),lambda:c.z(g,c.scale_debt))
    c.xor(g, i, j)
    c.ccx(i, j, g)
    c.free_([g])
    c.cx(i, P[0])
    c.xor(P[1], i, j)
    start = len(c.ops)
    bi, bj = c.hmr(i), c.hmr(j)

    def rebuild():
        e = and3(c, F[:3])
        for w, p, m in zip([i, j], specs(c.variant)[0], [bi, bj]):
            tmp = project(c, P + v, p)
            c.ccx(e, tmp, w)
            c.z(w, m)
            drop(c, P + v, p, tmp)
        unand3(c, F[:3], e)

    c.install(start, rebuild)
    c.free_([i, j])
    return F[:3]


def unscale(c, F, word, v, rest):
    signals = word + v[:len(v)-4] + rest
    g = c.alloc()[0]
    _, p1, p2 = specs(c.variant)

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
        c.ops.append(("HMR",g,c.scale_debt))
        c.free_([g])

    recover()
    return F + [g], repeat


