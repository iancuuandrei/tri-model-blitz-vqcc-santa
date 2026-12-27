# SPDX-License-Identifier: Apache-2.0
"""A two-bit reversible code on the top four scale classes."""

from rare import *

CODE = (0, 1, 3, 2)


def compute_orders(pre,post,U,V,k):
    from rankfit import search
    return [search(label,cols_,target.astype(int),1024) for label,cols_,target in [('i',pre,U),('j',pre,V),('h',post,k>=8)]]
def orders(pre,post,U,V,k):
    import json
    file=ROOT/'analysis'/'orders.json'
    if not file.exists():
        a=compute_orders(pre,post,U,V,k)
        file.write_text(json.dumps(a))
    return json.loads(file.read_text())

@lru_cache(None)
def specs(variant='root'):
    from oracle import words
    x = np.arange(1, 256, dtype=np.int64)
    k,q,P,u,y,r=words(x,variant)
    v = q - 128
    pre = cols(P, 19) + cols(v, 7)
    post = cols(y, 25) + cols(v, 3) + cols(r, 2)
    U = (k >= 8) & (k != 9)
    V = (k >= 8) & (k != 10)
    from rankfit import pick
    import json
    from rankfit import search
    order=orders(pre,post,U,V,k)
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
    c.small_debts=[c.bit(),c.bit()]
    c.install(len(c.ops),lambda:[c.z(x,m) for x,m in zip([i,j],c.small_debts)])
    c.scale_debt=c.bit()
    c.install(len(c.ops),lambda:c.z(g,c.scale_debt))
    c.xor(g, i, j)
    c.and_erase(i,j,g)
    c.cx(j, P[0])
    c.xor(P[1], i, j)
    start = len(c.ops)
    bi, bj = c.hmr(i), c.hmr(j)

    def rebuild():
        first=c.and_compute(a,b)
        e=c.and_compute(first,d)
        for w, p, m in zip([i, j], specs(c.variant)[0], [bi, bj]):
            tmp = project(c, P + v, p)
            c.ccx(e, tmp, w)
            c.z(w, m)
            drop(c, P + v, p, tmp)
        c.and_erase(first,d,e)
        c.and_erase(a,b,first)

    c.install(start, rebuild)
    c.free_([i, j])
    return F[:3]


def unscale(c, F, word, v, rest):
    signals = word + v[:3] + rest
    g = c.alloc()[0]
    _, p1, p2 = specs(c.variant)

    def recover():
        e = and3(c, F)
        tmp = project(c, signals, p1)
        c.ccx(e, tmp, g)
        drop(c, signals, p1, tmp)
        c.sat_phase=c.hmr(e)
        c.free_([e])
        c.cx(g, F[2])
        for t, p in zip(F[:2], p2):
            h = project(c, signals, p)
            c.ccx(g, h, t)
            drop(c, signals, p, h)

    def repeat():
        # End class bits are ordinary binary k. Compute and measure the
        # two lost bits of the saturation, then pay when the fold is reversed.
        for t,m in zip(F[:2],c.small_debts):
            c.x(t)
            h=c.and_compute(t,g)
            c.x(t);c.cx(h,t)
            c.ops.append(('HMR',h,m));c.free_([h])
        c.cx(g, F[2])
        c.ops.append(("HMR",g,c.scale_debt))
        c.free_([g])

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
