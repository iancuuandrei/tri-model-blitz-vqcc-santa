# SPDX-License-Identifier: Apache-2.0
"""Search paired low planes over GF(2). Coordinates are little endian."""
import sys
sys.path.insert(0,'inherited')
from synth import *
from ctypes import byref
lib47=CDLL(str(Path('relation_47.dll').resolve()))
def nativext(F,n,b,top=40):
    r=len(F)
    masks=[sum((x>>j&1)<<i for i,x in enumerate(F)) for j in range(n*b)]
    phi=(c_uint32*len(masks))(*masks)
    out=(c_uint32*top)();scores=(c_int*top)()
    m=lib47.extensions47(n,b,r,phi,top,out,scores)
    for v,s in zip(out[:m],scores[:m]):
        j=v.bit_length()-1
        yield [x^(F[j] if v>>i&1 else 0) for i,x in enumerate(F) if i!=j],s
def planes(phi,n,b,rng,limit=120):
    assert n*b<=128 and b<=12 and n<=31 and len(phi)<=31
    c=(c_uint32*384)()
    vals=[(x>>(n*j))&((1<<n)-1) for x in phi for j in range(b)]
    a=(c_uint32*len(vals))(*vals)
    s=(c_int*3)()
    t=lib47.pairs47(n,b,len(phi),a,c_uint64(rng.getrandbits(64)),limit,c,s)
    if t:
        return [tuple(c[i:i+3]) for i in range(0,(n*b-len(phi))//2*3,3)]
def fold_rows(C,m,n):
    """Simultaneously solve the mixed features for all bank rows."""
    D=[v*sum(1<<(j*n) for j in bits(c)) for c,y,z in C for v in (y,z)]
    S=span(D)
    high=[0]*len(D)
    assert len(S)==len(D)
    for i,x in enumerate(m):
        u=solve(S,x)
        assert u is not None
        for j in bits(u):high[j]|=1<<i
    return high,D,S
def polarized(H,C,V):
    # The AB term at the reference low point is essential. On the high
    # parity hyperplane it is an alternating bilinear form.
    return reduce(xor,(c for (c,y,z),h,g in zip(C,H[::2],H[1::2]) if (h&g&V).bit_count()&1),0)
def adjust(H,C,P,n,b,V,need,rng,limit=540):
    # Transvections within a fan leave every mixed row invariant. Update
    # each dual high vector and check the pure high correction together.
    if polarized(H,C,V)==need:return C,H,0
    S=span([v*sum(1<<(j*n) for j in bits(c)) for c,y,z in C for v in (y,z)])
    moves=[];Y=[]
    for i,(c,y,z) in enumerate(C):
        f=sum(1<<(j*n) for j in bits(c));Y.extend([y,z])
        K=perp([reduce(xor,(x>>(j*n) for j in bits(c)),0)&((1<<n)-1) for x in P],n)
        for v in K:
            if v in (y,z,y^z):continue
            u=solve(S,v*f)
            for k in [2*i,2*i+1]:moves.append((k,v,u))
    if not moves:return
    H=H.copy()
    for trial in range(1,limit+1):
        k,v,u=rng.choice(moves)
        if u>>k&1:v^=Y[k];u^=1<<k
        if not u:continue
        Y[k]^=v
        for i in bits(u):H[i]^=H[k]
        moves=[(i,x,w^u if w>>k&1 else w) for i,x,w in moves]
        if polarized(H,C,V)==need:
            return [(c,Y[2*i],Y[2*i+1]) for i,(c,_,_) in enumerate(C)],H,trial
def decompose(rows,n,b,V,need,rng,tries=12,price=99):
    F=perp(rows,n*b)
    assert len(rows)==76 and mul(V,rows)==0
    def space_candidates():
        r=len(F)
        if r<=21 and (n*b-r)&1 and r>1:
            for P,score in nativext(F,n,b,20):
                yield P,score
        d=min(r,n-1+(b>=7))
        d-=((n*b-d)&1)
        for k in range(d,-1,-2):
            if (n*b-k)//2>price:break
            if k==r:
                for _ in range(3):yield F,None
                continue
            if k==r-1 and r<=21 and k>0:continue
            for _ in range(tries):
                M={};P=[]
                while len(P)<k:
                    x=mul(rng.getrandbits(r),F)
                    if add(M,x,0) is None:P.append(x)
                yield P,None
    for P,s in space_candidates():
        if (n*b-len(P))//2>price:continue
        C=planes(P,n,b,rng)
        if not C:continue
        H,D,S=fold_rows(C,rows,n)
        result=adjust(H,C,P,n,b,V,need,rng)
        if result is None:continue
        C,H,it=result
        terms=[(y,z,H[2*j],H[2*j+1],c) for j,(c,y,z) in enumerate(C)]
        assert all(not ((h&V).bit_count()&1) for h in H)
        return terms,dict(b=b,n=n,dim=len(P),rank=n*b-len(F),walsh_capacity=s,switches=it)
def matrix(f,n=4,count=76):
    # Includes partial row, whose only two defined coordinates are 0,1.
    m=1<<n;mask=(1<<m)-1
    ans=[]
    for i in range(1,count+1):
        t=((f>>(m*i))^f)&mask
        ans.append((t>>1)^((t&1)*(mask>>1)))
    return ans
def high(x):
    return sum((((x>>(16*h))^x)&1)<<(h-1) for h in range(1,77))
def col(X,v):return sum(((x&v).bit_count()&1)<<i for i,x in enumerate(X))
def rows(y,z,h,g,c=0):
    return [(y if h>>i&1 else 0)^(z if g>>i&1 else 0) for i in range(75)]
def unit(a):
    i,j=divmod(a,16)
    return 1<<(j-1) if j else AL,0,1<<(i-1) if i else AH,0,0
def independent(X):
    # Quotient by pure low + pure high. Keep the two known positions in
    # the partial bank, without imposing any value on the other thirteen.
    S={};ix=[];reach=[]
    for j,M in enumerate(X):
        x=sum(v<<(15*i) for i,v in enumerate(M[:75]))^((M[75]&3)<<1125)
        v=add(S,x,1<<len(ix))
        if v is None:ix.append(j);reach.append(1<<j)
        else:
            for i in bits(v^(1<<len(ix))):reach[i]^=1<<j
    return ix,reach
def instance(k,w,dm,rng):
    T=wordcols(w[:,k*5:k*5+5]^(w[:,k*5-5:k*5] if k else 0))
    X=list(map(matrix,T));A,R=independent(X)
    pure=list(map(high,T))
    fixed=[sum((h>>i&1)<<(h-1) for h in range(1,77)) for i in range(7)]
    fixed.extend(col(X[i],v) for i in A for v in (1,2))
    fixed.extend(x^reduce(xor,(pure[i] for i,r in zip(A,R) if r>>j&1),0) for j,x in enumerate(pure))
    K=perp(fixed,76)
    free=[]
    for f in R:
        s=ALL
        for i in bits(f):
            if i%7<2:s=0
            s&=pack(dm[:,5*k+i//7])
        free.append(list(bits(s)))
    choices=[mul(rng.getrandbits(len(K)),K) for _ in range(1024)]
    wt=[sum(1<<(a//16) for a in set(b) if a%16==j) for b in free for j in range(3)]
    def score(V):
        m=(V<<1)^(V.bit_count()&1)
        return sum((m&x).bit_count() for x in wt)
    V=min((x for x in choices if x>>75),key=score)
    for i,F in enumerate(free):
        free[i]=[a for a in F if a%16>=3 or not (V>>(a//16-1)&1 if a>=16 else V.bit_count()&1)]
    return T,[X[i][:75] for i in A],R,[pure[i] for i in A],V,free,A
def quotient(X,pure,pool,holes,V,vs,ws,rng):
    # Force common low AND high dependencies. Solve refan and legal
    # completions as one linear system. The fixed high-parity row is
    # reconstructed last, after paying the reference-column bit.
    B=perp(vs,15);R=span(B);n=len(B)
    def syndrome(p):
        y,z,h,g,_=p
        r=0
        for v in vs:r=(r<<75)^(((h if (v&y).bit_count()&1 else 0)^(g if (v&z).bit_count()&1 else 0))&((1<<75)-1))
        for w in ws:r=(r<<15)^(y if (w&h).bit_count()&1 else 0)^(z if (w&g).bit_count()&1 else 0)
        return r
    M=list(map(syndrome,pool));S=span(M)
    masks=[];result=[0]*75;need=0
    for j,(x,ph,F) in enumerate(zip(X,pure,holes)):
        rhs=0
        for v in vs:rhs=(rhs<<75)^col(x,v)
        for w in ws:rhs=(rhs<<15)^mul(w,x)
        D=S.copy();moves=[unit(a) for a in F]
        for i,p in enumerate(moves):add(D,syndrome(p),1<<(len(pool)+i))
        m=solve(D,rhs)
        if m is None:return
        if M or F:
            u=rng.getrandbits(len(pool)+len(F))
            v=mul(u,M+[syndrome(t) for t in moves])
            m^=u^solve(D,v)
        P=pool+moves
        t=x.copy()
        flag=(ph&V).bit_count()&1
        for i in bits(m):
            y,z,h,g,_=P[i]
            if i<len(pool):flag^=(h&g&V).bit_count()&1
            else:
                a=F[i-len(pool)]
                if a%16==0:flag^=(V>>(a//16-1)&1 if a else V.bit_count()&1)
            for a in bits(h&((1<<75)-1)):t[a]^=y
            for a in bits(g&((1<<75)-1)):t[a]^=z
        for i,x in enumerate(t):
            r=solve(R,x)
            assert r is not None
            result[i]|=r<<(n*j)
        need^=flag<<j
        masks.append((m&((1<<len(pool))-1))^(sum(1<<F[i] for i in bits(m>>len(pool)))<<len(pool)))
    result.append(mul(V&((1<<75)-1),result))
    return result,B,masks,need
