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
    from class_opt import one_product
    fi,fj=[one_product([w[:63] for w in pre],f[:63].astype(int)) for f in (k!=9,x>3)]
    p9=one_product([w[:63] for w in post],(k[:63]!=9).astype(int))
    h=projection(pre,fj)
    coarse=conjunction(pre+[h],k>=8,PRE_CONJ)
    r1=quadratic(post,k>=8,POST)
    return [coarse,fi,fj],r1,[p9]

def projection(bits,feature):
    # The indicator for x>3 on the short branch is also a feature
    # of the larger membership test. Keep it through both evaluations.
    h=bits[0]*0
    for term in feature[1]:
        t=h*0+1
        for i in term:t&=bits[i]
        h^=t
    return h

def special(c,P,v,g,j,phase):
    from exception import patches
    c.cx(j,g)
    if phase:c.zp(g,6<<61)
    signals=P+v
    for delta,(mask,change) in zip([-2,-3],patches()):
        # Both the old and new points have the same linear projection.
        # Consequently this transvection also works on the way back.
        assert (mask&change).bit_count()%2==0
        def term(fn):
            evaluate(c,signals+[g],[i for i in range(len(signals)) if mask>>i&1],
                     [len(signals)],fn)
        t=c.alloc()[0]
        term(lambda a,b:c.and_compute(a,b,t))
        if phase:c.zp(t,delta<<61)
        for i,w in enumerate(signals):
            if change>>i&1:c.cx(t,w)
        term(lambda a,b:c.and_erase(a,b,t))
    c.cx(j,g)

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
    c.low_debt=c.bit()
    c.scale_debt=c.bit()
    c.x(a);i=c.and_compute(a,g);c.x(a)
    c.x(b);j=c.and_compute(b,g);c.x(b)
    c.cx(i,a);c.cx(j,b);c.cx(g,d)
    c.cx(j,P[0]);c.xor(P[1],i,j)
    # The 2^-2 turn in the final word is set exactly for k=9.
    # g XOR i is the required predicate while both flags are still present.
    c.cx(g,i);c.zp(i,1<<62);c.cx(g,i)
    special(c,P,v,g,j,True)
    # The OR is only needed as a phase on the forward pass.
    mg=c.hmr(g);c.z(i,mg);c.z(j,mg);c.cz(i,j,mg)
    mi,mj=c.hmr(i),c.hmr(j)
    c.free_([g,i,j])
    def rebuild():
        c.reclaim([g])
        first=c.and_compute(a,b)
        e=c.and_compute(first,d)
        (q1,q2),fi,fj=specs(c.variant)[0]
        joint=P+v
        aux=project(c,joint,fj)
        t1=project(c,joint+[aux],q1)
        t2=project(c,joint+[aux],q2)
        et1=c.and_compute(e,t1)
        c.ccx(et1,t2,g)
        c.and_erase(e,t1,et1)
        drop(c,joint+[aux],q2,t2)
        drop(c,joint+[aux],q1,t1)
        c.and_erase(first,d,e)
        c.and_erase(a,b,first)
        c.reclaim([i,j])
        c.ccx(g,aux,j)
        c.z(j,mj)
        drop(c,joint,fj,aux)
        tmp=project(c,joint,fi)
        c.ccx(g,tmp,i)
        c.z(i,mi)
        drop(c,joint,fi,tmp)
        c.z(g,c.scale_debt)
        special(c,P,v,g,j,False)
        c.cx(j,P[0]);c.xor(P[1],i,j)
        c.cx(i,a);c.cx(j,b);c.cx(g,d)
        c.z(a,c.low_debt)
        for q,t in zip([a,b],[i,j]):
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
        # k=8 and 9 both have a zero second bit.
        c.cx(g,F[1])
        for t, p in zip(F[:1], p2):
            h = project(c, signals, p)
            c.ccx(g, h, t)
            drop(c, signals, p, h)

    def repeat():
        # OR the two low bits with the high flag. Their old values
        # are available again when the divider reverses its saturation.
        c.cx(g,F[1])
        for t,bit in [(F[0],c.low_debt)]:
            h=c.and_compute(g,t)
            c.xor(h,t,g)
            c.ops.append(("HMR",t,bit))
            c.cx(h,t);c.cx(t,h);c.free_([h])
        c.cx(g, F[2])
        c.ops.append(("HMR",g,c.scale_debt))
        c.free_([g])

    recover()
    return F + [g], repeat

PRE=(27349098,73967239,75908321,12266015,123983217,120597599,40875522,30910588,80542566,94044825,48394418,93510364,12539259,20184598,79990803,51871017,21642076,36956104,98208357,66856912,71576232,76353206)
POST=(881892160,401155755,82115668,158756631,475414239,267354340,1031708024,947846439,421495221,589282564,477126544,579739000,945773831,948029569,613377728,173176221,730529686,997177070,996499188,351264767,419252204,488906880)
# Factor masks and zero-row witness indices for the 2-product & 3-product
# conjunction classifier on the 27 pre-MAIN signals (P + v + fj).
PRE_CONJ=(
    ((55211154,0),(131017114,1)),
    (130,137,189,87,100,225,159,253,181,85,134,196,171,240,215,213),
    ((9579013,1),(100857377,0),(122266745,0)),
)

def conjunction(bits,target,witness):
    # Solve two low-rank quadratic forms Q1(2), Q2(3) with Q1 & Q2 == target.
    # The witness stores factor masks and zero-row indices only; coefficients
    # are solved over GF(2) at build time.
    from prefix import solve
    def pack(v):
        return int.from_bytes(np.packbits(v.astype(np.uint8),bitorder='little'),'little')
    def make_L(b,one,masks):
        out=[]
        for m,p in masks:
            v=one if p else 0
            for i,col in enumerate(b):
                if m>>i&1:v^=col
            out.append(v)
        return out
    def to_terms(n,masks,sol):
        out=set()
        if sol&1:out^={()}
        for i in range(n):
            if sol>>(1+i)&1:out^={(i,)}
        idx=1+n
        for m,p in masks:
            l_terms=([()] if p else [])+[(i,) for i in range(n) if m>>i&1]
            for j in range(n):
                if sol>>idx&1:
                    for lt in l_terms:
                        if not lt:out^={(j,)}
                        else:
                            a=lt[0]
                            out^={(a,)} if a==j else {(min(a,j),max(a,j))}
                idx+=1
        return sorted(out)
    lm1,sel1,lm2=witness
    b=[pack(x) for x in bits]
    n=len(b);y_m=pack(target);one=(1<<len(target))-1
    ones=[i for i in range(len(target)) if target[i]]
    msel=sum(1<<i for i in ones+list(sel1))
    cols1=[one]+b+[L&c for L in make_L(b,one,lm1) for c in b]
    sol1=solve([c&msel for c in cols1],y_m)
    assert sol1 is not None
    q1=0
    for j,c in enumerate(cols1):
        if sol1>>j&1:q1^=c
    assert (q1&y_m)==y_m
    cols2=[one&q1]+[c&q1 for c in b]+[(L&c)&q1 for L in make_L(b,one,lm2) for c in b]
    sol2=solve(cols2,y_m)
    assert sol2 is not None
    t1=to_terms(n,lm1,sol1)
    t2=to_terms(n,lm2,sol2)
    assert len(factors(t1)[1])==2 and len(factors(t2)[1])==3
    return ([],t1),([],t2)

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
    keys=[()]+[(i,) for i in range(n)]+list(combinations(range(len(v)),2))
    ans=solve([(1<<len(target))-1]+[pack(b) for b in bits]+[a&b for a,b in combinations(v,2)],pack(target))
    assert ans is not None
    out=set()
    for j,key in enumerate(keys):
        if not (ans>>j)&1:continue
        if not key:out^={()}
        if len(key)==1:out^={key}
        if len(key)==2:
            for a in cols[key[0]]:
                for b in cols[key[1]]:
                    out^={tuple(sorted({a,b}))}
    assert len(factors(out)[1])==8
    return [],sorted(out)
