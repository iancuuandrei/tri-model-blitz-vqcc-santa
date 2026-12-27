# SPDX-License-Identifier: Apache-2.0
"""A complete three-point alternative. Build the cache, solve the
off-point tensor, fit point shifts on partitions and close point residuals.
It consumes angle words only. It never reads a saved space or a plan."""
from discover import *
from material import canonical
import subprocess
M76=(1<<76)-1
def on(x,p):return compress(x>>p)&M76
def sub(P,x):return mul(solve(span(P),x),P)
def raw_high(t,V,n,rng):
    # Force the independent pure-high output residues into the initial bank
    # subspace. The other coordinates can safely be perturbed at three points.
    pure=[]
    for i in range(35):
        h=t.p[i]
        for j,f in zip(t.J,t.F):
            if f>>i&1:h^=t.p[j]
        if h and add(span(HB+pure),h,0)==None:pure.append(h)
    assert all(not odd(x&V) for x in pure)
    H=HB.copy();gates=[]
    def grow(x,y):
        assert solve(span(H),x&y)==None and not odd(x&y&V)
        gates.append((lift(x<<1),lift(y<<1)));H.append(x&y)
    def draw():return mul(rng.getrandbits(len(H)),H)
    while len(H)<7+n-len(pure):
        x,y=draw(),draw()
        if not odd(V&x&y) and solve(span(H),x&y)==None:grow(x,y)
    for i,p in enumerate(pure):
        if solve(span(H),p)!=None:return
        for trial in range(1000):
            x=draw();T=span(H+[x&y for y in H]);m=solve(T,p)
            if m==None:continue
            y=mul(m>>len(H),H)
            grow(x,y);break
        else:return
    return gates,H
def make_cache(t,V,pts,rng):
    d=44 if t.b==24 else 47
    high=raw_high(t,V,d,rng)
    if not high:return
    G,H=high
    lowgates=[]
    for m in sorted(range(1,16),key=int.bit_count):
        if m&(m-1):
            def mon(a):return pack((np.arange(A)&a)==a)
            lowgates.append((mon(m&-m),mon(m&(m-1))))
    G=lowgates+G
    # Maintain full coordinate rank in every point projection, not just
    # in the unperturbed high space. This guarantees a rank-one tail lift.
    S=[span(H) for _ in range(4)]
    for j in range(68-d):
        i=j%2
        for attempt in range(10000):
            x,y=[mul(rng.getrandbits(len(H)),H) for _ in range(2)]
            if odd(x&y&V):continue
            v=[x&y]*4;v[i]^=y;v[2]^=x
            if any(solve(s,z)!=None for s,z in zip(S,v)):continue
            for s,z in zip(S,v):add(s,z,0)
            G.append((lift(x<<1)^delta(pts[i]),lift(y<<1)^delta(pts[2])))
            break
        else:return
    W=[ALL,*ADDR,*[x&y for x,y in G]]
    assert len(W)==len(span(W))==91
    L=[];parts=[]
    for p,r in zip(pts,[3,3,5]):
        group=[j%r for j in range(76)];rng.shuffle(group)
        masks=[sum((x==g)<<j for j,x in enumerate(group)) for g in range(r)]
        parts.append(masks)
        for mask in masks[1:]:
            b=mul(solve(span([on(x,p) for x in W]),mask),W)
            assert on(b,p)==mask
            L.append((delta(p),b))
    for j in [0,2,1,3,4,5,6,7]:
        x,y=L[j];G.append((x,y));W.append(x&y)
    assert len(W)==len(span(W))==99
    return G,W,parts
def offcover(t,V,pts,W,rng):
    off=[i for i in range(1,16) if i not in pts]
    domain=ALL^sum(delta(p) for p in pts)
    HW=[W[0],*W[5:12],*W[23:91]]
    H=span([compress(x)for x in HW])
    def hi(x):return mul(solve(H,x<<1),HW)
    def lo(x):return sum(delta(off[i]) for i in bits(x))
    P=[];F=[];idx=list(range(t.b));rng.shuffle(idx)
    for a in range(0,t.b,8):
        sel=idx[a:a+8];b=len(sel)
        rows=transpose([t.X[t.J[i]][j-1] for i in sel for j in off])
        rows.append(mul(V&U,rows))
        hit=None
        for d in (12,10,8):
            for it in range(3):
                hit=next(pairs(rows,12,b,V,rng,count=1,dmax=d),None)
                if hit:break
            if hit:break
        if not hit:return
        ts,synd,meta=hit
        for y,z,h,g,f in ts:
            P.append((hi(g)^lo(y),hi(h)^lo(z)))
            F.append(mul(f,[t.F[i] for i in sel]))
    R=t.t.copy()
    for (x,y),f in zip(P,F):
        for j in bits(f):R[j]^=x&y
    # Fit the single missing pure-high direction with an anchor product.
    B=span([v&domain for v in W[:91]])
    while True:
        x,y=[mul(rng.getrandbits(len(HW)),HW) for _ in range(2)]
        if solve(B,x&y&domain)==None:break
    P.append((x,y));F.append(0)
    for j,v in enumerate(R):
        m=solve(B,v&domain)
        if m==None:
            F[-1]|=1<<j
            R[j]^=x&y;m=solve(B,R[j]&domain)
        assert m!=None
        R[j]^=mul(m,W)
        assert not R[j]&domain
    if not F[-1]:P.pop();F.pop()
    return P,F,R
def fit(t,pts,W,parts,P,F,R,rng):
    # A shift is constant within one label class. Its quadratic residue
    # is also constant there and can be absorbed in the linear label fit.
    # Alternate updates of the low offsets and the residual column basis.
    log=[];extra=[];pre=len(P)
    for p,groups in zip(pts,parts):
        rows=[on(R[j],p) for j in t.J]
        f=[sum(((mask>>j)&1)<<i for i,j in enumerate(t.J)) for mask in F]
        factors=[(on(y,p),on(x,p)) for x,y in P]
        shifts=[];pivots=[]
        for it in range(3):
            selected=list(range(t.b));rng.shuffle(selected)
            limit=2*len(P)//(max(h.bit_count()for h in groups)-1)
            cand=[rng.getrandbits(t.b) for _ in range(limit)]
            if len(span(cand))<limit:continue
            updates=[];depth=limit
            for group in groups:
                first=group&-group;rest=group^first
                def diff(x):return (x^(-int(bool(x&first))))&rest
                # One AVX-sized binary system per group, dropping the
                # constant coordinate, and joint fan contractions.
                coeff=[]
                for xy,fan in zip(factors,f):
                    tag=sum(odd(c&fan)<<(76*j) for j,c in enumerate(cand))
                    coeff.extend(diff(v)*tag for v in xy)
                rhs=sum(diff(mul(c,rows))<<(76*j) for j,c in enumerate(cand))
                m=solve(span(coeff),rhs)
                if m==None:break
                updates.append(m)
            if len(updates)==len(groups):shifts=updates;pivots=cand;break
        if not shifts:
            for depth in range(limit-1,0,-1):
                cand=[rng.getrandbits(t.b) for _ in range(depth)]
                if len(span(cand))<depth:continue
                updates=[]
                for group in groups:
                    first=group&-group;rest=group^first
                    def diff(x):return (x^(-int(bool(x&first))))&rest
                    coeff=[]
                    for xy,fan in zip(factors,f):
                        tag=sum(odd(c&fan)<<(76*j)for j,c in enumerate(cand))
                        coeff.extend(diff(v)*tag for v in xy)
                    rhs=sum(diff(mul(c,rows))<<(76*j) for j,c in enumerate(cand))
                    m=solve(span(coeff),rhs)
                    if m==None:break
                    updates.append(m)
                if len(updates)==len(groups):shifts=updates;pivots=cand;break
        assert shifts
        def offset(i):return lift(sum(g for g,m in zip(groups,shifts) if m>>i&1))&delta(p)
        for j,(x,y) in enumerate(P):
            u,v=x^offset(2*j),y^offset(2*j+1)
            for i in bits(F[j]):R[i]^=(x&y)^(u&v)
            P[j]=(u,v)
        B=span(groups);S=span([on(x,p)for x in W[:91]])
        n=0
        for r in R:
            z=on(r,p)
            if add(B,z,0)!=None:continue
            g=mul(solve(S,z),W)
            extra.append((delta(p),g));n+=1
        log.append(dict(point=p,groups=len(groups),eliminated=len(pivots),residual=n))
    P=extra+P
    T=span(W+[x&y for x,y in P])
    assert all(solve(T,v)!=None for v in t.t)
    return P,log,pre
def instance(k,seed,root):
    w=np.load('inherited/guarded.npz')['angle_words']
    t=Dataset(w,k);check(t);rng=Random(31147*k+seed)
    for trial in range(30):
        V=t.parity(rng);pts=sorted(rng.sample(range(3,16),3))
        hit=make_cache(t,V,pts,rng)
        if not hit:continue
        G,W,parts=hit
        off=offcover(t,V,pts,W,rng)
        if not off:continue
        P,stats,pre=fit(t,pts,W,parts,*off,rng)
        break
    else:raise ValueError(('no point construction',k))
    B=span(W)
    assert all(solve(B,x)!=None and solve(B,y)!=None for x,y in P)
    Q=span(W+[x&y for x,y in P]);co=[solve(Q,x)for x in t.t]
    fan=[sum((m>>j&1)<<i for i,m in enumerate(co)) for j in range(99+len(P))]
    filtered=[(p,f) for p,f in zip(P,fan[99:])if f]
    P=[p for p,f in filtered];fan=fan[:99]+[f for p,f in filtered]
    labels=[next(bits(x&65535)) for x,y in G[-6:]]
    record=dict(k=k,trial=trial,seed=seed,points=pts,projection=hex((V<<1)|odd(V)),pure=44 if t.b==24 else 47,
            mixed=24 if t.b==24 else 21,labels=8,pre=pre,fit=stats,products=len(P))
    print(record,flush=True)
    (root/f'point{k}.json').write_text(json.dumps(dict(**record,G=G,W=W,P=P,fan=fan,omitted=labels))+'\n')
    (root/f'subspaces{k}.json').write_text(json.dumps(dict(**record,cache=list(map(hex,canonical(W))),augmented=list(map(hex,canonical(W+[x&y for x,y in P])))))+'\n')
    def pair(z):return f'{z&((1<<64)-1)} {z>>64}'
    buf=[f'{len(P)} 3',' '.join(map(str,labels)),*(pair(solve(B,delta(p))>>1) for p in pts)]
    buf.extend(pair(solve(B,x)>>1)+' '+pair(solve(B,y)>>1)for x,y in P)
    buf.extend(hex(x)[2:] for x in W[1:])
    (root/f'input{k}.0.txt').write_text('\n'.join(buf)+'\n')
    return record
if __name__=='__main__':
    root=Path(sys.argv[1]);root.mkdir(exist_ok=True)
    for k in map(int,sys.argv[2:]):instance(k,908,root)
