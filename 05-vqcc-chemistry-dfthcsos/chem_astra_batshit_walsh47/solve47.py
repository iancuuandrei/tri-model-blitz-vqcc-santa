# SPDX-License-Identifier: Apache-2.0
"""Generate all ten coded FeMoCo loaders from the numerical angle table."""
from walsh import *
from window import fmt
import hashlib
def odd(cols,n,b,V,need,rng):
    # A single feature dependence supplies one full high vector h. The
    # coefficient of h^2=h vanishes after contraction by V. This solves
    # *all* missing polarized reference signs by one linear system.
    N=n*b
    assert N&1
    for _ in range(90):
        C=[(rng.randrange(1,1<<b),*rng.sample(range(1,1<<n),2)) for i in range((N+1)//2)]
        D=[v*sum(1<<(j*n) for j in bits(c)) for c,y,z in C for v in (y,z)]
        K=kernel(D)
        if len(K)!=1:continue
        S=span(D)
        H=[0]*(N+1)
        for i,x in enumerate(cols):
            for j in bits(solve(S,x)):H[j]|=1<<i
        diff=polarized(H,C,V)^need
        eq=[0]*b
        for i,(c,y,z) in enumerate(C):
            for j in bits(c):
                if K[0]>>(2*i)&1:eq[j]^=H[2*i+1]
                if K[0]>>(2*i+1)&1:eq[j]^=H[2*i]
        a=[(1|sum(((x>>j)&1)<<(k+1) for k,x in enumerate(eq))) if V>>j&1 else 0 for j in range(76)]
        v=solve(span(a),2*diff)
        if v is None:continue
        for j in bits(K[0]):H[j]^=v
        assert polarized(H,C,V)==need
        return [(y,z,H[2*j],H[2*j+1],c) for j,(c,y,z) in enumerate(C)],dict(b=b,n=n,dim=0,rank=len(span(cols)),odd_dependency=True)

def eliminate_last(Z,B,m,X,pure,pool,holes,V,vs,ws,rng):
    # Grow a left annihilator from the first columns. Only the last
    # output has to fund a new relation. Solve for its motion in the
    # exact nullspace of *all* earlier constraints.
    n=len(B);b=len(X);mask=(1<<((b-1)*n))-1
    prev=[x&mask for x in Z[:75]]
    D=kernel(prev)
    S=span(ws)
    D=[v for v in D if add(S,v,0) is None]
    if not D:return
    h=holes[-1]
    pool2=pool+[unit(a) for a in h]
    def syn(p):
        y,z,a,g,_=p
        r=0
        for v in vs:r=(r<<75)^(((a if (y&v).bit_count()%2 else 0)^(g if (z&v).bit_count()%2 else 0))&((1<<75)-1))
        for w in ws:r=(r<<15)^(y if (w&a).bit_count()%2 else 0)^(z if (w&g).bit_count()%2 else 0)
        return r
    K=kernel(list(map(syn,pool2)))
    if not K:return
    for t in range(1,min(1<<len(D),100)):
        v=mul(t,D)
        A=[(y if (v&a).bit_count()%2 else 0)^(z if (v&g).bit_count()%2 else 0) for y,z,a,g,_ in pool2]
        rhs=mul(mul(v,Z)>>((b-1)*n),B)
        j=solve(span([mul(q,A) for q in K]),rhs)
        if j is None:continue
        u=mul(j,K)
        res=Z.copy(); parity=0
        diff=[0]*75
        for j in bits(u):
            y,z,a,g,_=pool2[j]
            if j<len(pool):parity^=(a&g&V).bit_count()&1
            else:
                p=h[j-len(pool)]
                if p%16==0:parity^=(V>>(p//16-1)&1 if p else V.bit_count()&1)
            for i in bits(a&((1<<75)-1)):diff[i]^=y
            for i in bits(g&((1<<75)-1)):diff[i]^=z
        T=span(B)
        for i,x in enumerate(diff):res[i]^=solve(T,x)<<((b-1)*n)
        res[75]=mul(V&((1<<75)-1),res)
        assert not mul(v,res)
        m[-1]^=(u&((1<<len(pool))-1))^(sum(1<<h[i] for i in bits(u>>len(pool)))<<len(pool))
        return res,parity<<(b-1)

def try_group(X,P,pool,F,V,rng,vs,r,price,bonus=False):
    b=len(X)
    ws=[rng.getrandbits(75) for j in range(r)]
    a=quotient(X,P,pool,F,V,vs,ws,rng)
    if a is None:return
    Z,B,m,c=a
    n=len(B)
    if bonus:
        extra=eliminate_last(Z,B,m,X,P,pool,F,V,vs,ws,rng)
        if extra is None:return
        Z,y=extra;c^=y
    if len(span(Z))>2*price:return
    if n*b==2*price-1:t=odd(Z,n,b,V,c,rng)
    else:t=decompose(Z,n,b,V,c,rng,price=price)
    if t:
        ts,stats=t
        stats.update(products=len(ts),low=len(vs),high=r+int(bonus),adaptive=bonus)
        return [(mul(y,B),mul(z,B),a,g,d) for y,z,a,g,d in ts],m,stats

def directions(pool,F):
    # A previous plane gives an active refan at v except when both low
    # vectors vanish. Score all directions, including each slot's holes.
    h=np.zeros(32768,np.int32)
    for y,z,*_ in pool:
        for w in [y,z,y^z]:h[w]+=1
    def transform(h):
        for j in range(15):
            g=h.reshape(-1,2,1<<j)
            a=g[:,0].copy()
            g[:,0]+=g[:,1];g[:,1]=a-g[:,1]
        return h
    active=(3*len(pool)-transform(h))//4
    def weights(f):
        h=np.zeros(32768,np.int32)
        for a in f:h[1<<(a%16-1) if a%16 else AL]+=1
        return (len(f)-transform(h))//2
    score=active+np.minimum.reduce([weights(f) for f in F])
    return list(map(int,np.argsort(-score,kind='stable')[:128]))
def solve_group(X,P,pool,F,V,rng,effort):
    b=len(X);u=len(pool)+min(map(len,F))
    lines=[]
    # n, number of common high conditions, adaptive last, product budget, retries
    if b==6:
        if u>=143:lines.extend([(14,4,True,35,effort),(14,5,False,35,effort)])
        if u>=110:lines.extend([(14,2,True,36,effort),(14,3,False,36,effort)])
        if u>=77:lines.append((14,1,False,37,effort))
        lines.append((15,0,False,38,10 if pool else 1))
    else:
        assert b==5
        if u>=148:lines.append((13,0,False,33,effort*3))
        lines.append((14,0,False,35,20))
    ranked=directions(pool,F) if u>=77 else []
    for n,r,e,price,attempts in lines:
        for i in range(attempts):
            if n==15:vs=[]
            elif n==14:
                vs=[ranked[i%len(ranked)]]
            else:
                a=[rng.randrange(1,4) for j in range(15)]
                vs=[sum((x>>t&1)<<j for j,x in enumerate(a)) for t in (0,1)]
                if len(span(vs))<2:continue
            res=try_group(X,P,pool,F,V,rng,vs,r,price,e)
            if res:
                res[2]['try_index']=i
                return res

def synthesize(k,raw,dm,seed,effort):
    rng=Random(seed+1907*k)
    T,X,R,P,V,F,A=instance(k,raw,dm,rng)
    idx=sorted(range(len(A)),key=lambda i:(len(F[i]),rng.random()))
    # The third block has fewer refans. Give it the flexible slots except
    # when the last five can realistically remove two low directions.
    if len(idx)==24 or len(F[idx[-5]])<38:
        idx[12:]=idx[-6:]+idx[12:-6]
    pool=[];groups=[]
    for j in range(0,len(idx),6):
        for trial in range(100):
            if j<12:
                tail=idx[j:12];rng.shuffle(tail);idx[j:12]=tail
            elif trial:
                tail=idx[j:j+6];rng.shuffle(tail);idx[j:j+6]=tail
            I=idx[j:j+6]
            if j>=12:I=sorted(I,key=lambda i:len(F[i])+3*rng.random())
            t=solve_group([X[i] for i in I],[P[i] for i in I],pool,[F[i] for i in I],V,rng,effort)
            if t:break
        else:raise ValueError(('no group',k,j))
        terms,m,rep=t
        fans=[R[i] for i in I];rep.update(outputs=[A[i] for i in I],trial=trial)
        groups.append(rep)
        for fan,mask in zip(fans,m):
            for i in bits(mask):
                if i<len(pool):pool[i]=(*pool[i][:4],pool[i][4]^fan)
                else:
                    a=i-len(pool)
                    for bit in bits(fan):T[bit]^=1<<a
        pool.extend((y,z,h,g,mul(c,fans)) for y,z,h,g,c in terms)
    delta=np.zeros((1219,5),np.int64)
    for i,x in enumerate(T):
        delta[:,i//7]|=np.unpackbits(np.frombuffer(x.to_bytes(153,'little'),np.uint8),bitorder='little')[:1219].astype(np.int64)<<(i%7)
    values=delta^raw[:,5*k-5:5*k]
    changes=values!=raw[:,5*k:5*k+5]
    assert not np.any(changes&~dm[:,5*k:5*k+5])
    return T,pool,V,values,dict(k=k,rank=len(A),products=len(pool),bank_parity=hex(V),groups=groups,seed=seed,edits=int(changes.sum()))

def run(dst,keys,seed=1271,effort=8):
    from build47 import generate
    dest=Path(dst);dest.mkdir(exist_ok=True)
    data=dict(np.load('inherited/guarded.npz'))
    w=data['angle_words'].astype(np.int64)
    dm=deadmask(w,data['tree_edges'])
    assert dm.sum()==2315
    records=[]
    for k in keys:
        start=time.time()
        T,pool,V,values,rec=synthesize(k,w,dm,seed,effort)
        print(k,'cost before cache',rec['products'],[r['products'] for r in rec['groups']],rec['edits'],round(time.time()-start,2),flush=True)
        w[:,5*k:5*k+5]=values
        assert np.array_equal(deadmask(w,data['tree_edges']),dm)
        path=dest/f'angle_k_{k}.plan'
        rec.update(generate(T,pool,V,path,seed+k))
        print(k,'CCX',rec['ccx'],round(time.time()-start,2),flush=True)
        records.append(rec)
        (dest/f'report{k}.json').write_text(json.dumps(rec,indent=2)+'\n')
        np.savez(dest/'factor.npz',**dict(data,angle_words=w.astype(data['angle_words'].dtype)))
    print('coded total',sum(r['ccx'] for r in records))
if __name__=='__main__':run(sys.argv[1],list(map(int,sys.argv[4:])) or CODED,int(sys.argv[2]),int(sys.argv[3]))
