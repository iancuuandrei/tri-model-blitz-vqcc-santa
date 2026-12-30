# SPDX-License-Identifier: Apache-2.0
"""C-4: synthesize 68 bank products. Search for phase-independent, closed
representations by exchanging the paired feature basis at fixed relation space."""
from synth import *
from window import fmt
HB=(1<<75)-1

def c4kernel(targets,out,reach):
    # Every mixed column must be in the parity hyperplane V. At the final
    # bank only columns 0,1,2 are fixed. The rest are padding coordinates.
    H=[sum(((i>>b)&1)<<(i-1) for i in range(1,77)) for b in range(7)]
    pure=[sum((((x>>(16*h))^x)&1)<<(h-1) for h in range(1,77)) for x in targets]
    for i in out:H+=hcol(mixed(targets[i]))[:2]
    for j in range(len(targets)):
        H.append(pure[j]^reduce(xor,(pure[i] for i,f in zip(out,reach) if f>>j&1),0))
    return perp(H,76),pure

class Narrow(Cache):
    def __init__(self,V,rng):
        super().__init__()
        self.lines=self.lines[:15]
        self.lines[3]='scratch 79'
        self.values={q:v for q,v in self.values.items() if q<57}
        self.S={};add(self.S,ALL,1<<128)
        for q,v in self.values.items():add(self.S,v,1<<q)
        raw={i:sum(((h>>(i-4))&1)<<(h-1) for h in range(1,77)) for i in range(4,11)}
        def lift(t):
            return sum(65535<<(16*(i+1)) for i in bits(t))&ALL
        for t in range(57,125):
            ids=list(raw)
            for _ in range(1000):
                a=rng.getrandbits(len(ids)); b=rng.getrandbits(len(ids))
                u=mul(a,list(raw.values()));v=mul(b,list(raw.values()))
                f=u&v
                if (f&V).bit_count()%2 or solve(self.S,lift(f))!=None:continue
                raw[t]=f; self.values[t]=lift(f)
                add(self.S,lift(f),1<<t)
                self.lines.append(fmt(sum(1<<ids[i] for i in bits(a)),sum(1<<ids[i] for i in bits(b)),t))
                break
            else:raise ValueError('cache stalled')
        self.H=[solve(self.S,lift((1<<i)^((V>>i&1)<<75))) for i in range(75)]+[0]
        assert None not in self.H and len(self.S)==91

def discrepancy(P,V):
    return reduce(xor,(s for y,z,h,g,s in P if (V&g&h).bit_count()%2),0)
def switch(raw,phi,n,b,V,need,rng,limit=250):
    # Transvections of a single feature within its fan-out fiber leave
    # the span and the Lovasz price unchanged. Update the bank coordinates
    # contravariantly. Only the pure bank parity needs rescoring.
    if discrepancy(raw,V)==need:return raw,0
    F=[];Y=[];A=[];R=[];C=[];candidates=[]
    for y,z,h,g,s in raw:
        cv=sum(1<<(n*i) for i in bits(s))
        R.append(s)
        F.extend((cv*y,cv*z));Y.extend((y,z));A.extend((h,g));C.append(cv)
        K=perp(project([n*i for i in bits(s)],n,phi),n)
        if len(K)>2:
            for v in K:
                if v not in (y,z,y^z):candidates.extend([(2*len(R)-2,v),(2*len(R)-1,v)])
    S=span(F)
    if not candidates or len(S)<len(F):return None,0
    steps=[(p,v,solve(S,C[p//2]*v)) for p,v in candidates]
    for trial in range(1,limit+1):
        p,v,w=rng.choice(steps)
        change=v^(Y[p] if (w>>p)&1 else 0)
        w^=((w>>p)&1)<<p
        if not w:continue
        Y[p]^=change
        for j in bits(w):A[j]^=A[p]
        steps=[(q,a,u^(w if u>>p&1 else 0)) for q,a,u in steps]
        test=reduce(xor,(s for i,s in enumerate(R) if (A[2*i]&A[2*i+1]&V).bit_count()&1),0)
        if test==need:
            P=[(Y[2*i],Y[2*i+1],A[2*i],A[2*i+1],s) for i,s in enumerate(R)]
            for j in range(b):
                def value(terms):return reduce(xor,(sum(x<<(i*n) for i,x in enumerate(rows_from(t))) for t in terms if t[-1]>>j&1),0)
                assert value(P)==value(raw)
            return P,trial
    return None,limit

def c4solve(X,F,pre,V,rng,b,attempts=25):
    n=15; full=(1<<75)-1
    for attempt in range(attempts):
        extra=[rng.getrandbits(len(pre)) if attempt else 0 for i in range(b)]
        T=[x[:75] for x in X]
        need=F
        for j,m in enumerate(extra):
            for i in bits(m):
                p=pre[i];t=rows_from(p)
                T[j]=[x^y for x,y in zip(T[j],t)]
                need^=((p[2]&p[3]&V).bit_count()&1)<<j
        rows=[sum(x[i]<<(15*j) for j,x in enumerate(T)) for i in range(75)]
        rows.append(mul(V&full,rows))
        N=n*b; null=perp(rows,N)
        if b!=6 or len(null)!=15:continue
        for phi in good_extension(null,15,b,rng,8):
            raw=expand(rows,phi,15,b,rng)
            if raw is None:continue
            val,moves=switch([(y,z,h,g,s) for s,y,z,h,g in raw],phi,n,b,V,need,rng)
            if val:return val,extra,moves,attempt
        if not pre:return
def test(k,folder,num):
    w=np.load('coded/factor.npz')['angle_words']
    targets=wordcols(w[:,k*5:k*5+5]^w[:,k*5-5:k*5])
    out,reach=basis(Cache(),targets)
    K,pure=c4kernel(targets,out,reach)
    r=len(out);rng=Random(616*k);ts=time.time()
    print('V',k,r,len(K),flush=True)
    for it in range(num):
        V=mul(rng.getrandbits(len(K)),K)
        if V>>75:break
    else:raise RuntimeError('no V')
    cache=Narrow(V,rng)
    print('cache',len(cache.values),flush=True)
    idx=list(range(r))
    for j in range(num):
        rng.shuffle(idx)
        sl=idx[:6]
        X=[mixed(targets[out[i]]) for i in sl]
        need=sum((((pure[out[i]]&V).bit_count())&1)<<u for u,i in enumerate(sl))
        t=c4solve(X,need,[],V,rng,6)
        if t:
            print('first',k,j,t[2:],time.time()-ts,flush=True)
            return
    print('no',num,time.time()-ts,flush=True)
def odd_cover(rows,n,b,V,target,rng):
    # One feature more than the rank. Its dependence supplies an arbitrary
    # bank vector. Its square is linear over GF(2), so all b missing
    # parities can be fitted simultaneously at no additional product.
    N=n*b
    for _ in range(60):
        coeff=[];forms=[]
        for i in range((N+1)//2):
            s=rng.randint(1,(1<<b)-1)
            y,z=rng.sample(range(1,1<<n),2)
            f=sum(1<<(j*n) for j in bits(s))
            coeff.extend([f*y,f*z]);forms.append((y,z,s))
        ker=kernel(coeff)
        if len(ker)!=1:continue
        S=span(coeff)
        A=[0]*(N+1)
        for i,row in enumerate(rows):
            for j in bits(solve(S,row)):A[j]|=1<<i
        d=ker[0]
        eq=[0]*b
        mismatch=target
        for i,(y,z,s) in enumerate(forms):
            a,g=A[2*i:2*i+2]
            p,q=(d>>(2*i))&1,(d>>(2*i+1))&1
            if (a&g&V).bit_count()%2:mismatch^=s
            for j in bits(s):eq[j]^=(g*p)^(a*q)
        sig=[sum(((e>>j&1)<<(i+1)) for i,e in enumerate(eq))+1 if V>>j&1 else 0 for j in range(76)]
        t=solve(span(sig),mismatch*2)
        if t is None:continue
        for i in bits(d):A[i]^=t
        val=[(y,z,A[2*i],A[2*i+1],s) for i,(y,z,s) in enumerate(forms)]
        assert discrepancy(val,V)==target
        return val
def reduce_final(X,need,pool,V,rng,b,effort=20,holes=None):
    # Select a low direction with many available refans. Fit two left
    # dependencies, then choose a third from the kernel of the first five
    # blocks. Only the sixth output has to fund that last dependency.
    P=[rows_from(t)[:75] for t in pool]
    if holes is None:holes=[[] for j in X]
    opt=[]
    if b==5 and len(pool)+min(map(len,holes))>=149 and os.getenv('C4_OPTIMIZE'):
        from tail import directions
        opt=directions(pool,holes,rng)
    rhs0=[hcol(x[:75]) for x in X]
    def active(v):
        return sum(((t[0]&v).bit_count()|(t[1]&v).bit_count())&1 for t in pool)
    def rowsonly(x):return x[:75]
    def folds(x,H,forms):
        for i in bits(forms):x=[a^c for a,c in zip(x,H[i])]
        return x
    for it in range(effort):
        v=max((AL^rng.getrandbits(15)&rng.getrandbits(15)&rng.getrandbits(15) for i in range(40)),key=active)
        vs=[v]
        if opt and it<effort-2:
            vs=opt.pop(0)
        elif b==5 and it<effort-2 and len(pool)+min(map(len,holes))>=150:
            m=[rng.randint(1,3) for _ in range(15)]
            vs=[sum(((x>>j)&1)<<i for i,x in enumerate(m)) for j in range(2)]
        B=perp(vs,15);S=span(B);n=len(B)
        direct=b==6 and min(map(len,holes))+len(pool)>=118 and it%2==0
        zs=[rng.getrandbits(75) for j in range((3 if direct else 2) if b==6 else 0)]
        def syn(t):
            y,z,h,g,_=t
            c=0
            for v in vs:c=(c<<75)^((((y&v).bit_count()&1)*h^((z&v).bit_count()&1)*g)&HB)
            for w in zs:c=(c<<15)^((h&w).bit_count()%2*y)^((g&w).bit_count()%2*z)
            return c
        M=[syn(t) for t in pool]
        R=span(M);extra=[]
        for hh in holes:extra.append([syn(cell(a)) for a in hh])
        def rhs(j):
            c=0
            for v in vs:c=(c<<75)^mul(v,rhs0[j])
            for w in zs:c=(c<<15)^mul(w,X[j])
            return c
        masks=[]
        for j in range(b):
            U=R.copy()
            for i,y in enumerate(extra[j]):add(U,y,1<<(len(pool)+i))
            masks.append(solve(U,rhs(j)))
        if None in masks:continue
        ext=[P+[rows_from(cell(a))[:75] for a in hh] for hh in holes]
        for j in range(b):
            K=kernel(M+extra[j])
            masks[j]^=mul(rng.getrandbits(len(K)),K)
        T=[folds(x[:75],p,m) for x,p,m in zip(X,ext,masks)]
        if b==6 and not direct:
            N=perp([d for x in T[:-1] for d in hcol(x)],75)
            L=span(zs); N=[z for z in N if add(L,z,0) is None]
            free=[folds([0]*75,ext[-1],u) for u in K]
            for j in range(1,min(1<<len(N),1024)):
                a=mul(j,N)
                u=solve(span([mul(a,x) for x in free]),mul(a,T[-1]))
                if u is not None:
                    masks[-1]^=mul(u,K)
                    T[-1]=folds(T[-1],free,u)
                    break
            else:continue
        rows=[sum(solve(S,x[i])<<(n*j) for j,x in enumerate(T)) for i in range(75)]
        rows.append(mul(V&HB,rows))
        target=need
        for j,m in enumerate(masks):
            for i in bits(m):
                if i<len(pool):target^=((pool[i][2]&pool[i][3]&V).bit_count()&1)<<j
                elif holes[j][i-len(pool)]%16==0:
                    h=holes[j][i-len(pool)]//16
                    target^=(((V>>(h-1))&1) if h else V.bit_count()%2)<<j
            masks[j]=(m&((1<<len(pool))-1))^(sum(1<<holes[j][t] for t in bits(m>>len(pool)))<<len(pool))
        if n==13:
            val=odd_cover(rows,n,b,V,target,rng)
            if val:return [(mul(y,B),mul(z,B),h,g,s) for y,z,h,g,s in val],masks,0,it
            continue
        phi=perp(rows,14*b)
        if b==6:
            if len(phi)<12:continue
            if len(phi)>12:phi=phi[:12]
            raw=expand(rows,phi,14,b,rng)
            if raw is None:continue
            val,moves=switch([(y,z,h,g,s) for s,y,z,h,g in raw],phi,14,b,V,target,rng)
            if val:return [(mul(y,B),mul(z,B),h,g,s) for y,z,h,g,s in val],masks,moves,it
        else:
            # There are fourteen residual low coordinates. Pairing each
            # output separately attains the full-space bound of 35.
            raw=expand(rows,[],14,b,rng)
            val,moves=switch([(y,z,h,g,s) for s,y,z,h,g in raw],[],14,b,V,target,rng)
            if val:return [(mul(y,B),mul(z,B),h,g,s) for y,z,h,g,s in val],masks,moves,it

def build_reduced(k,root,write,seed=616,w=None,dead=None):
    cache=Cache()
    if w is None:w=np.load(Path(root)/'factor.npz')['angle_words']
    targets=wordcols(w[:,k*5:k*5+5]^(w[:,k*5-5:k*5] if k else 0))
    out,reach=basis(cache,targets)
    K,pure=c4kernel(targets,out,reach)
    r=len(out); rng=Random(seed*max(k,1))
    for _ in range(1000):
        V=mul(rng.getrandbits(len(K)),K)
        if V>>75:break
    else:raise ValueError('incompatible last bank')
    if k==9 and dead is not None and os.getenv('C4_OPTIMIZE'):
        # Select among valid V's for fewest parity-constrained holes on
        # the two slots used in a simultaneous two-direction elimination.
        def loss(u):
            return sum((u&m).bit_count() for m in blocked)
        blocked=[sum(int(dead[h*16+l,k*5+s])<<(h-1) for h in range(1,77)) for s in (3,4) for l in range(3)]
        alt=[mul(rng.getrandbits(len(K)),K) for _ in range(4096)]
        V=min([V]+[x for x in alt if x>>75],key=loss)
    cache=Narrow(V,rng)
    idx=list(range(r));pool=[];groups=[]
    support=sum(65535<<(16*(i+1)) for i in bits(V))^(65535 if V.bit_count()&1 else 0)
    heldout=support&sum(7<<(16*i) for i in range(77))
    available=[]
    for f in reach:
        m=ALL if dead is not None else 0
        for q in bits(f):
            if q%7<2:m=0
            if m:m&=pack(dead[:,k*5+q//7])
        available.append(list(bits(m&~heldout)))
    idx.sort(key=lambda i:len(available[i]))
    for j in range(0,r,6):
        for attempt in range(100):
            stop=(12 if j<12 and dead is not None else r)
            tail=idx[j:stop];rng.shuffle(tail);idx[j:stop]=tail
            if j==12 and dead is not None:
                # Put the most flexible output last, where it can buy a
                # third dependent row for the full six-output group.
                if k==9 and os.getenv('C4_OPTIMIZE'):
                    idx[12:]=sorted(idx[12:],key=lambda i:len(available[i])+rng.random()*.5)
                else:
                    idx[12:]=sorted(idx[12:],key=lambda i:len(available[i])+rng.random()*7)
                    idx[17],idx[-1]=idx[-1],idx[17]
            sl=idx[j:j+6];X=[mixed(targets[out[i]]) for i in sl]
            need=sum((((pure[out[i]]&V).bit_count())&1)<<u for u,i in enumerate(sl))
            if j==12 and dead is not None and attempt<4:
                t=reduce_final(X,need,pool,V,rng,6,8,[available[i] for i in sl])
            elif len(idx)-j>6 and j>=18 and attempt<4:t=reduce_final(X,need,pool,V,rng,6,8,[available[i] for i in sl])
            elif len(idx)-j>6:t=c4solve(X,need,pool,V,rng,6,2)
            else:t=reduce_final(X,need,pool,V,rng,len(sl),30 if len(sl)==5 else 8,[available[i] for i in sl])
            if t:break
        else:raise RuntimeError('exhausted closure attempts')
        terms,maps,moves,trial=t
        groups.append(dict(indices=sl,attempt=attempt,trial=trial,moves=moves,products=len(terms)))
        F=[reach[i] for i in sl]
        for h,mask in enumerate(maps):
            for m in bits(mask):
                if m<len(pool):
                    *head,s=pool[m]
                    pool[m]=(*head,s^F[h])
                else:
                    a=m-len(pool)
                    for q in bits(F[h]):
                        assert dead[a,5*k+q//7]
                        targets[q]^=1<<a
                        w[a,5*k+q//7]^=1<<(q%7)
        for y,z,h,g,s in terms:
            assert not ((h&V).bit_count()&1 or (g&V).bit_count()&1)
            pool.append((y,z,h,g,mul(s,F)))
        print('block',k,j,attempt,trial,moves,len(terms),flush=True)
    path=Path(write)/f'angle_k_{k}.plan'
    cost=cache.compile(targets,pool,path)
    print('cost',k,cost,flush=True)
    return dict(k=k,ccx=cost,bank_parity=hex(V),groups=groups,seed=seed)

if __name__=='__main__':
    root,write=sys.argv[1:3]
    Path(write).mkdir(exist_ok=True)
    stats=[]
    for k in map(int,sys.argv[3:]):
        t0=time.time()
        stats.append(build_reduced(k,root,write))
        print(k,'seconds',time.time()-t0,flush=True)
        (Path(write)/'report.json').write_text(json.dumps(stats,indent=2)+'\n')
