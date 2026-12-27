# SPDX-License-Identifier: Apache-2.0
"""A two-bit reversible code on the top four scale classes."""

from rare import *

@lru_cache(None)
def specs(m):
    from oracle import words,setup
    x=np.arange(1,256,dtype=np.int64)
    k,q,p,u,y,r=words(x,m)
    row=setup(m);m=row["m"]
    pre=(cols(p,26-m) if row['pre'] else cols(u,27-m))+cols(q,m)
    post=cols(y,25)+cols(q,m-4)+cols(r,2)
    U=(k>=8)&(k!=9);V=(k>=8)&(k!=10)
    def fit(xs):
        a=synth(xs,(k>=8).astype(int))
        b=[synth([w[:63] for w in xs],z[:63].astype(int)) for z in (U,V)]
        print('scale classifiers',m,len(xs),[len(p[0]) for p in (a,*b)],cost([a,*b]),flush=True)
        return a,b
    a,b=fit(pre)
    h,r=fit(post)
    return [a,*b],h,r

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
    from oracle import setup
    code=setup(c.variant)["code"]
    assert code[0]==0 and sorted(code)==list(range(4))
    a,b,d,g=F
    start=len(c.ops)
    c.low_debt=c.bit(),c.bit()
    c.scale_debt=c.bit()
    c.x(a);i=c.and_compute(a,g);c.x(a)
    c.x(b);j=c.and_compute(b,g);c.x(b)
    c.cx(i,a);c.cx(j,b);c.cx(g,d)
    def transfer():
        for h in range(2):
            if (code[3]>>h)&1:c.cx(i,P[h])
            if (code[2]>>h)&1:c.cx(j,P[h])
    transfer()
    # The OR is only needed as a phase on the forward pass.
    mg=c.hmr(g);c.z(i,mg);c.z(j,mg);c.cz(i,j,mg)
    mi,mj=c.hmr(i),c.hmr(j)
    c.free_([g,i,j])
    def rebuild():
        c.reclaim([g])
        e=and3(c,[a,b,d])
        base,fi,fj=specs(c.variant)[0]
        joint=P+v
        tmp0=project(c,joint,base)
        c.ccx(e,tmp0,g)
        drop(c,joint,base,tmp0)
        c.ops.append(("HMR",e,c.fold_e_phase));c.free_([e])
        c.reclaim([i,j])
        for w,p,m in [(i,fi,mi),(j,fj,mj)]:
            tmp=project(c,joint,p)
            c.ccx(g,tmp,w)
            c.z(w,m)
            drop(c,joint,p,tmp)
        c.z(g,c.scale_debt)
        transfer()
        c.cx(i,a);c.cx(j,b);c.cx(g,d)
        for q,t,m in zip([a,b],[i,j],c.low_debt):
            c.z(q,m)
            c.x(q);c.and_erase(q,g,t);c.x(q)
    c.install(start,rebuild)
    return F[:3]


def unscale(c, F, word, v, rest):
    signals = word + v[:-4] + rest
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
        # OR the two low bits with the high flag. Their old values
        # are available again when the divider reverses its saturation.
        for t,bit in zip(F[:2],c.low_debt):
            h=c.and_compute(g,t)
            c.xor(h,t,g)
            c.ops.append(("HMR",t,bit))
            c.cx(h,t);c.cx(t,h);c.free_([h])
        c.cx(g, F[2])
        c.ops.append(("HMR",g,c.scale_debt))
        c.free_([g])

    recover()
    return F + [g], repeat

