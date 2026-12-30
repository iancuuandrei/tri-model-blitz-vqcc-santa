# SPDX-License-Identifier: Apache-2.0
from rare import *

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

def unscale(c, F, word, v, rest):
    signals = word + v[:3] + rest
    g = c.alloc()[0]
    p1,p2=c.posts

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
