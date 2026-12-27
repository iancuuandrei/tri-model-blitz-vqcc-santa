# SPDX-License-Identifier: Apache-2.0
"""Search on native Windows. Overlap old products and free zero-amplitude
cells to force low and high contractions. Recompute every downstream delta.
"""
from planes import *
@lru_cache(None)
def discover():return CDLL(str(Path('discover.dll').resolve()))
def check(t):
    table=[sum(((x>>j)&1)<<i for i,x in enumerate(t.t)) for j in range(A)]
    idx=(c_uint32*35)();fan=(c_uint64*35)()
    n=discover().quotient47((c_uint64*A)(*table),idx,fan)
    assert t.J==idx[:n] and t.F==fan[:n]
def contractions(pool,holes,rng,count=64):
    pairs=(c_uint32*(2*len(pool)))(*(v for t in pool for v in t[:2]))
    weights=(c_uint32*16)(*(min(sum(a%16==i for a in h) for h in holes) for i in range(16)))
    out=(c_uint32*count)()
    discover().contract47(len(pool),pairs,weights,out,c_uint64(rng.getrandbits(63)),count)
    return list(out)
def toggle(a):
    h,l=divmod(a,16)
    return (1<<(l-1) if l else 32767,0,1<<(h-1) if h else U,0,0)
def restrict(X,H,P,V,need,rng,vs,zs):
    # Rank-two contraction of each product and rank-one contraction of each
    # free input. A common RHS mapping is shared across all outputs.
    b=len(X)
    Q=perp(vs,15)
    n=len(Q)
    def syn(x):
        y,z,h,g,_=x
        r=0
        for v in vs:r=(r<<75)^((odd(y&v)*h^odd(z&v)*g)&U)
        for w in zs:r=(r<<15)^(odd(w&h)*y^odd(w&g)*z)
        return r
    M=[syn(p)for p in P]
    S=span(M);T=span(Q)
    maps=[];Y=[]
    for j,x in enumerate(X):
        r=0
        for v in vs:r=(r<<75)^mul(v,x)
        for w in zs:r=(r<<15)^sum(odd(w&q)<<i for i,q in enumerate(x))
        B=S.copy();K=[]
        for i,a in enumerate(H[j]):
            z=add(B,syn(toggle(a)),1<<(len(P)+i))
            if z!=None:K.append(z)
        mask=solve(B,r)
        if mask is None:return
        if K:mask^=mul(rng.getrandbits(len(K)),K)
        maps.append(mask)
        y=x.copy()
        for i in bits(mask):
            if i<len(P):
                p=P[i]
                need^=odd(p[2]&p[3]&V)<<j
            else:
                a=H[j][i-len(P)];p=toggle(a)
                if a%16==0:need^=odd(V&p[2])<<j
            for l in bits(p[0]):y[l]^=p[2]&U
            for l in bits(p[1]):y[l]^=p[3]&U
        Y.append(y)
    rows=transpose([x for col in Y for x in col])
    if vs:
        rows=[sum(solve(T,(v>>(15*j))&32767)<<(n*j)for j in range(b)) for v in rows]
    rows.append(mul(V&U,rows))
    rank=len(span(rows))
    return n,Q,rows,maps,need,Y,rank
def block(t,idx,V,P,rng,phase,budget=24):
    b=len(idx)
    # Constrained cells of bank 76 impose a hard parity on points 0,1,2.
    H=[[a for a in t.holes[i] if a%16>=3 or not odd(toggle(a)[2]&V)] for i in idx]
    X=[t.X[t.J[i]] for i in idx]
    need=sum(odd(V&t.p[t.J[i]])<<j for j,i in enumerate(idx))
    tries=[]
    if phase>=2:
        vv=contractions(P,H,rng)
        if b==6:
            # Remove one low and three bank directions, then pair 72 features.
            for v in [32767,*vv[:budget]]:
                active=sum(odd(u&v) or odd(z&v) for u,z,*rest in P)
                if min(map(len,H))+len(P)<112:continue
                if active+min(sum(odd(toggle(a)[0]&v) for a in holes) for holes in H)<72:continue
                tries.append(([v],3))
        elif b==5:
            tries.extend(([],d)for d in [13,11,9,7,5] if 15*d<=len(P)+min(map(len,H))+3 for _ in range(4))
    if b==6:tries.append(([],0))
    else:tries.extend(([],d) for d in [5,3,1])
    for h,(vs,d) in enumerate(tries):
        zs=[rng.getrandbits(75) for _ in range(d)]
        R=restrict(X,H,P,V,need,rng,vs,zs)
        if not R:continue
        n,Q,rows,maps,goal,Y,rank=R
        if b==6 and vs and rank>72:continue
        for terms,m,meta in pairs(rows,n,b,V,rng,count=180,dmax=n-1):
            if goal!=m:continue
            val=[(mul(y,Q),mul(z,Q),a,c,f)for y,z,a,c,f in terms]
            verify_matrix(val,Y,V,goal)
            meta.update(indices=idx,products=len(terms),low=vs,high=d,step=h)
            return val,maps,H,meta
def candidate(t,rng,V,seed):
    pool=[];edits=[];groups=[]
    idx=list(range(t.b))
    rng.shuffle(idx)
    idx.sort(key=lambda i:len(t.holes[i]))
    for j in range(0,t.b,6):
        end=min(j+6,t.b)
        for attempt in range(14):
            if j<12:
                stop=12 if attempt<2 else len(idx)
                a=idx[j:stop];rng.shuffle(a);idx[j:stop]=a
            elif j==12 and t.b==24:
                if attempt:
                    a=sorted(idx[j:],key=lambda i:len(t.holes[i])+rng.uniform(0,20))
                    idx[j:]=a
            elif j==12 and t.b==23:
                # The last five will use the cheaper high-contraction solver.
                if attempt>0:
                    a=idx[j:];rng.shuffle(a);idx[j:]=a
            else:
                a=idx[j:];rng.shuffle(a);idx[j:]=a
            sl=idx[j:end]
            hit=block(t,sl,V,pool,rng,j//6)
            if hit:break
        else:return
        ts,maps,H,meta=hit;meta.update(attempt=attempt);groups.append(meta)
        labels=[t.F[i] for i in sl]
        for u,mask in enumerate(maps):
            for i in bits(mask):
                if i<len(pool):pool[i]=(*pool[i][:-1],pool[i][-1]^labels[u])
                else:edits.append((H[u][i-len(pool)],labels[u]))
        for y,z,h,g,f in ts:pool.append((y,z,h,g,mul(f,labels)))
    return dict(k=t.k,projection=V,seed=seed,groups=groups,terms=pool,edits=edits)
def choose(w,k,dead,runs,start,verbose=True):
    t=Dataset(w,k,dead);check(t)
    best=None
    for it in range(runs):
        seed=1777*k+start+it;rng=Random(seed);V=t.parity(rng)
        if not V or t.b not in [23,24]:return generic(t,rng)
        hit=candidate(t,rng,V,seed)
        if not hit:continue
        key=lambda r:(len(r['terms']),len(r['edits']))
        if best is None or key(hit)<key(best):
            best=hit
            if verbose:print('hit',k,seed,key(hit),[m['products'] for m in hit['groups']],flush=True)
    if not best:return generic(t,Random(111+k))
    return best
def edit(w,dead,result):
    k=result['k']
    for a,f in result['edits']:
        for q in bits(f):
            addr=5*k+q//7
            assert dead[a,addr]
            w[a,addr]^=1<<(q%7)
def generic(t,rng):
    # All 35 outputs are supported, including tables with no compatible
    # partial-bank parity. Pair their low features and fit the last row.
    terms=[];groups=[]
    for j in range(0,t.b,6):
        sl=list(range(j,min(t.b,j+6)))
        X=[t.X[t.J[i]] for i in sl]
        R=transpose([x for col in X for x in col]);b=len(sl)
        R.append(0)
        cover=None
        if b==6:
            for d in (14,12,10):
                for val,_,meta in pairs(R,15,b,0,rng,count=3,dmax=d):
                    cover=val;break
                if cover:break
        if not cover:
            cover=[]
            for l,i in enumerate(sl):
                for m in range(0,15,2):
                    cover.append((1<<m,(2<<m)&32767,X[l][m],X[l][m+1] if m<14 else 0,1<<l))
            meta={'rank':len(span(R))}
        base=[t.F[i] for i in sl]
        small=[sum(4**i for i in bits(f))*(z&3) for y,v,h,g,f in cover for z in (y,v)]
        rhs=sum((row(t.t[t.J[j]],l)^t.p[t.J[j]])>>75<<(2*i+l-1) for i,j in enumerate(sl)for l in (1,2))
        tail=solve(span(small),rhs)
        assert tail!=None
        for i,(y,v,h,g,f) in enumerate(cover):
            terms.append((y,v,h|(((tail>>(2*i))&1)<<75),g|(((tail>>(2*i+1))&1)<<75),mul(f,base)))
        groups.append(dict(indices=sl,products=len(cover),**meta))
    return dict(k=t.k,projection=0,seed=0,groups=groups,terms=terms,edits=[])
def do(source,folder,ks,runs,lock=True,start=1971):
    root=Path(folder);root.mkdir(exist_ok=True)
    Z=dict(np.load(source));w=Z['angle_words'];orig=w.copy()
    dead=deadmask(w,Z['tree_edges'])
    for k in ks:
        allow=None if lock and k+1 in [5,7,11] else dead
        result=choose(w,k,allow,runs,start)
        edit(w,dead,result)
        print(k,result['projection'],len(result['terms']),len(result['edits']),flush=True)
        (root/f'cover{k}.json').write_text(json.dumps(result)+'\n')
    assert np.array_equal(deadmask(w,Z['tree_edges']),dead) and not np.any((orig!=w)&~dead)
    np.savez(root/'factor.npz',**Z)
if __name__=='__main__':
    do(sys.argv[1],sys.argv[2],list(map(int,sys.argv[4:])),int(sys.argv[3]))
