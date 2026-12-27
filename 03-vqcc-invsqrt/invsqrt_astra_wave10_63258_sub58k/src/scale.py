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
    h=projection(pre)
    coarse=quadratic(pre+[h],k>=8,PRE)
    r1=quadratic(post,k>=8,POST)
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
    a,b,d,g=F
    start=len(c.ops)
    c.low_debt=c.bit(),c.bit()
    c.scale_debt=c.bit()
    c.x(a);i=c.and_compute(a,g);c.x(a)
    c.x(b);j=c.and_compute(b,g);c.x(b)
    c.cx(i,a);c.cx(j,b);c.cx(g,d)
    c.cx(j,P[0]);c.xor(P[1],i,j)
    # The OR is only needed as a phase on the forward pass.
    mg=c.hmr(g);c.z(i,mg);c.z(j,mg);c.cz(i,j,mg)
    mi,mj=c.hmr(i),c.hmr(j)
    c.free_([g,i,j])
    def rebuild():
        c.reclaim([g])
        first=c.and_compute(a,b)
        e=c.and_compute(first,d)
        base,fi,fj=specs(c.variant)[0]
        joint=P+v
        def extra(w,emit):
            evaluate(c,joint,*axes(),lambda x,y:emit(x,y,w))
        aux=c.alloc()[0];extra(aux,c.and_compute)
        tmp0=project(c,joint+[aux],base)
        c.ccx(e,tmp0,g)
        drop(c,joint+[aux],base,tmp0)
        extra(aux,c.and_erase)
        c.and_erase(first,d,e)
        c.and_erase(a,b,first)
        c.reclaim([i,j])
        for w,p,m in [(i,fi,mi),(j,fj,mj)]:
            tmp=project(c,joint,p)
            c.ccx(g,tmp,w)
            c.z(w,m)
            drop(c,joint,p,tmp)
        c.z(g,c.scale_debt)
        c.cx(j,P[0]);c.xor(P[1],i,j)
        c.cx(i,a);c.cx(j,b);c.cx(g,d)
        for q,t,m in zip([a,b],[i,j],c.low_debt):
            c.z(q,m)
            c.x(q);c.and_erase(q,g,t);c.x(q)
    c.install(start,rebuild)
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

PRE=(67350052, 4746182, 127735882, 35882495, 92472249, 23050575, 7574005, 45382813, 112478606, 47667858, 124129265, 43609353, 64074828, 30022714, 23773812, 35377841, 3072060, 14534359, 68694488, 59414654, 100191547, 133068929)

POST=(411029234, 671476448, 1062011651, 1013658340, 563126806, 643117390, 249162209, 123396540, 87133567, 891023496, 213099320, 274552637, 53824613, 223875797, 656094260, 296014691, 481371948, 1047864216, 734031957, 504131128, 6785007, 1030576348)

def quadratic(bits,target,projection):
    # Project onto a 22-dimensional space, solve all quadratic
    # coefficients there, and pull the form back to physical controls.
    # The projections are witnesses, not circuit data or function values.
    from itertools import combinations
    from prefix import solve
    def pack(v):
        return int.from_bytes(np.packbits(v.astype(np.uint8),bitorder='little'),'little')
    n=len(bits)
    unpack=lambda m:[j for j in range(n) if m>>j&1]
    cols=[unpack(m) for m in projection]
    v=[pack(np.bitwise_xor.reduce([bits[i] for i in col],axis=0)) for col in cols]
    keys=[()]+[(i,) for i in range(len(v))]+list(combinations(range(len(v)),2))
    ans=solve([(1<<len(target))-1]+v+[a&b for a,b in combinations(v,2)],pack(target))
    assert ans is not None
    out=set()
    for j,key in enumerate(keys):
        if not (ans>>j)&1:continue
        if not key:out^={()}
        if len(key)==1:out^={(i,) for i in cols[key[0]]}
        if len(key)==2:
            for a in cols[key[0]]:
                for b in cols[key[1]]:
                    out^={tuple(sorted({a,b}))}
    assert len(factors(out)[1])==8
    return [],sorted(out)
