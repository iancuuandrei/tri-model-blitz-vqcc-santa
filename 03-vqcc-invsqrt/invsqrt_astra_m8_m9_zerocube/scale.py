# SPDX-License-Identifier: Apache-2.0
"""A two-bit reversible code on the top four scale classes."""

from rare import *

CODE = (0, 1, 3, 2)


@lru_cache(None)
def specs(variant='root'):
    from oracle import words,config
    x = np.arange(1, 256, dtype=np.int64)
    k,q,P,u,y,r=words(x,variant)
    m=config(variant)['s'][0]
    v = q - (1<<m)
    spec=config(variant)
    pre = (cols(u,27-m) if spec.get('postfold') else cols(P,26-m)) + cols(v, m)
    post = cols(y, 25) + cols(v, 3 if spec.get('W',24)==24 else 1) + cols(r, 2)
    U = (k >= 8) & (k != 9)
    V = (k >= 8) & (k != 10)
    from rankfit import pick
    import json
    order=[list(range(len(pre))),list(range(len(pre))),list(range(len(post)))]
    r0=[pick(pre,x.astype(int),p) for x,p in zip([U,V],order[:2])]
    r1=pick(post,(k>=8).astype(int),order[2])
    from class_opt import one_product
    r2 = [one_product([w[:63] for w in post], f[:63].astype(int)) for f in (U,V)]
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
    # END discards its high class wire. This earlier cut sees g again
    # during the inverse, so it can also pay END's measurement phase.
    c.scale_debt=c.bit()
    c.install(len(c.ops),lambda:c.z(g,c.scale_debt))
    c.xor(g, i, j)
    c.ccx(i, j, g)
    c.free_([g])
    from lift import config
    code=config(c.variant)['code']
    assert code[1]==code[2]^code[3] and code[0]==0
    for pos in range(2):
        if code[2]>>pos&1:c.cx(j,P[pos])
        if code[3]>>pos&1:c.cx(i,P[pos])
    start = len(c.ops)
    bi, bj = c.hmr(i), c.hmr(j)

    def rebuild():
        constrained=len(c.free)==2
        if constrained:e=and3(c,F[:3])
        else:
            first=c.and_compute(a,b)
            e=c.and_compute(first,d)
        for w, p, m in zip([i, j], specs(c.variant)[0], [bi, bj]):
            tmp = project(c, P + v, p)
            c.ccx(e, tmp, w)
            c.z(w, m)
            drop(c, P + v, p, tmp)
        if constrained:unand3(c,F[:3],e)
        else:
            c.and_erase(first,d,e)
            c.and_erase(a,b,first)

    c.install(start, rebuild)
    c.free_([i, j])
    return F[:3]


def unscale(c, F, word, v, rest):
    from lift import config
    signals = word + v[:3 if config(c.variant).get('W',24)==24 else 1] + rest
    g = c.alloc()[0]
    _, p1, p2 = specs(c.variant)

    def recover():
        e = and3(c, F)
        tmp = project(c, signals, p1)
        c.ccx(e, tmp, g)
        drop(c, signals, p1, tmp)
        if len(v)==6:unand3(c,F,e)
        else:
            c.sat_phase=c.hmr(e)
            c.free_([e])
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


