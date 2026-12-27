# SPDX-License-Identifier: Apache-2.0
"""A two-bit reversible code on the top four scale classes."""

from rare import *

CODE = (0, 1, 3, 2)


@lru_cache(None)
def specs():
    x = np.arange(1, 256, dtype=np.int64)
    k, q, P = frontend(x)
    a = np.array(CODE)[k - 7]
    P ^= a
    v = q - 128
    u = 2 * P + correction()[(P >> 7) + 2048]
    y, r = main(q, u)
    pre = cols(P, 19) + cols(v, 7)
    post = cols(y, 25) + cols(v, 3) + cols(r, 2)
    U = (k >= 8) & (k != 9)
    V = (k >= 8) & (k != 10)
    r0 = [synth(pre, f.astype(int)) for f in (U, V)]
    r1 = synth(post, (k >= 8).astype(int))
    r2 = [synth([w[:63] for w in post], f[:63].astype(int)) for f in (U, V)]
    for extra, _ in [*r0, r1, *r2]:
        assert not extra
    return r0, r1, r2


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
    c.xor(g, i, j)
    c.ccx(i, j, g)
    c.free_([g])
    c.cx(j, P[0])
    c.xor(P[1], i, j)
    start = len(c.ops)
    bi, bj = c.hmr(i), c.hmr(j)

    def rebuild():
        if len(c.free)<2:
            from functions import mcx
            for w, p, m in zip([i, j], specs()[0], [bi,bj]):
                tmp=project(c,P+v,p)
                mcx(c,F[:3]+[tmp],w,v)
                c.z(w,m)
                drop(c,P+v,p,tmp)
            return
        e = and3(c, F[:3])
        for w, p, m in zip([i, j], specs()[0], [bi, bj]):
            tmp = project(c, P + v, p)
            c.ccx(e, tmp, w)
            c.z(w, m)
            drop(c, P + v, p, tmp)
        unand3(c, F[:3], e)

    c.install(start, rebuild)
    c.free_([i, j])
    return F[:3]


def unscale(c, F, word, v, rest):
    signals = word + v[:3] + rest
    g = c.alloc()[0]
    _, p1, p2 = specs()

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
        # Return the carry wire via a fresh measurement. Only the phase predicate is now needed.
        m = c.hmr(g)
        c.free_([g])
        e = and3(c, F)
        tmp = project(c, signals, p1)
        c.cz(tmp, e, m)
        drop(c, signals, p1, tmp)
        unand3(c, F, e)

    recover()
    return F + [g], repeat


if __name__ == "__main__":
    print([cost(p) for p in (specs()[0], [specs()[1]], specs()[2])])
    from front import *

    c = Tape(36)
    F, d, v = front_start(c)
    D = div1(c, d, v)
    P = div2(c, D, v)
    f = saturate(c, F, P, v)

    def ref(x):
        k, q, p = frontend(x)
        return [np.minimum(7, k), p ^ np.array(CODE)[np.maximum(0, k - 7)]]

    test(c, [f, P], ref)
