# SPDX-License-Identifier: Apache-2.0
"""A two-bit reversible code on the top four scale classes."""

from rare import *

CODE = (0, 1, 3, 2)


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
    from formulae import projection_order
    # A single hidden affine product distinguishes all 4 codes on the
    # exceptional x, after which both cofactors have one-product solutions.
    h=projection(pre)
    order0=[14,4,11,10,17,21,25,7,20,23,26,18,16,24,22,5,8,12,2,13,9,19,1,6,3,0,15]
    coarse=pick(pre+[h], (k>=8).astype(int), order0)
    assert coarse is not None
    r1=pick(post,(k>=8).astype(int),projection_order)
    from class_opt import one_product
    r0=[coarse]+[one_product([w[:63] for w in pre],f[:63].astype(int)) for f in (U,V)]
    r2 = [one_product([w[:63] for w in post], f[:63].astype(int)) for f in (U,V)]
    for extra, _ in [*r0, r1, *r2]:
        assert not extra
    return r0, r1, r2

def axes():
    return [[k for k in range(26) if mask>>k&1] for mask in (57426837,26220961)]

def projection(bits):
    a,b=axes()
    return np.bitwise_xor.reduce([bits[i] for i in a],axis=0)&np.bitwise_xor.reduce([bits[i] for i in b],axis=0)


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
    c.cx(j, P[0])
    c.xor(P[1], i, j)
    start = len(c.ops)
    bi, bj = c.hmr(i), c.hmr(j)

    def rebuild():
        first=c.and_compute(a,b)
        e=c.and_compute(first,d)
        base,fi,fj=specs(c.variant)[0]
        # Reuse the preimage bit of the normalization class after consuming
        # its AND. This makes room for a third classifier input on 36 wires.
        joint=P+v
        def extra(w,emit):
            evaluate(c,joint,*axes(),lambda x,y:emit(x,y,w))
        aux=c.alloc()[0];extra(aux,c.and_compute)
        tmp0=project(c,joint+[aux],base)
        above=c.and_compute(e,tmp0)
        extra(aux,c.and_erase)
        for w, p, m in zip([i, j], [fi,fj], [bi, bj]):
            tmp = project(c, P + v, p)
            c.ccx(above, tmp, w)
            c.z(w, m)
            drop(c, P + v, p, tmp)
        c.and_erase(e,tmp0,above)
        phase=c.hmr(tmp0);c.free_([tmp0])
        c.reclaim([aux])
        extra(aux,lambda a,b,w:c.cand_compute(a,b,w,phase))
        cheby(c,joint+[aux],None,base,phase=phase)
        extra(aux,lambda a,b,w:c.cand_erase(a,b,w,phase))
        c.free_([aux])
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
        for t, p in zip(F[:2], p2):
            h = project(c, signals, p)
            c.ccx(g, h, t)
            drop(c, signals, p, h)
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
