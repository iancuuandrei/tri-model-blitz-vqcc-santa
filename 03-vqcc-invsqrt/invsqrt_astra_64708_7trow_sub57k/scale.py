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
    from searchscale import fit
    from class_opt import one_product
    import json
    def refine(points):
        return [one_product([w[:63] for w in points], f[:63].astype(int)) for f in (U,V)]
    pre_axes,coarse=fit(pre,k>=8,True)
    _,post_coarse=fit(post,k>=8,False)
    result=(pre_axes,coarse,refine(pre),post_coarse,refine(post))
    (ROOT/'analysis'/'orders.json').write_text(json.dumps(result,indent=2))
    return result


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
    # The joint decoder will return g, so measure it here without
    # constructing another copy of i OR j on the reverse path.
    start=len(c.ops)
    mg=c.hmr(g)
    c.z(i,mg);c.z(j,mg);c.cz(i,j,mg)
    c.cx(j, P[0])
    c.xor(P[1], i, j)
    bi,bj=c.hmr(i),c.hmr(j)

    def rebuild():
        first=c.and_compute(a,b)
        e=c.and_compute(first,d)
        axes,coarse,refinements,_,_=specs(c.variant)
        sig=P+v
        u=c.alloc()[0]
        evaluate(c,sig,*axes,lambda x,y:c.and_compute(x,y,u))
        word=project(c,sig+[u],coarse)
        c.and_compute(e,word,g)
        evaluate(c,sig,*axes,lambda x,y:c.and_erase(x,y,u))
        for w,p,m in zip([i,j],refinements,[bi,bj]):
            tmp=project(c,sig,p)
            c.ccx(g,tmp,w)
            c.z(w,m)
            drop(c,sig,p,tmp)
        m=c.hmr(word);c.free_([word])
        c.reclaim([u])
        evaluate(c,sig,*axes,lambda x,y:c.cand_compute(x,y,u,m))
        cheby(c,sig+[u],None,coarse,phase=m)
        evaluate(c,sig,*axes,lambda x,y:c.cand_erase(x,y,u,m))
        c.free_([u])
        c.and_erase(first,d,e)
        c.and_erase(a,b,first)
        c.xor(P[1],i,j)
        c.cx(j,P[0])

    c.install(start, rebuild)
    c.free_([g,i,j])
    return F[:3]


def unscale(c, F, word, v, rest):
    signals = word + v[:3] + rest
    g = c.alloc()[0]
    _,_,_,p1,p2 = specs(c.variant)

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
