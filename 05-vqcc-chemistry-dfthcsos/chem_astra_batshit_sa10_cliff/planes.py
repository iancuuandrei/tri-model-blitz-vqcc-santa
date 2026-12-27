# SPDX-License-Identifier: Apache-2.0
"""Exact reconstruction using grouped Walsh annihilators and narrow residuals."""
from algebra import *
import ctypes as ct
def drop_equation(phi,n,m):
    """Select a codimension-one restriction of the annihilator by Walsh plane counts."""
    k=len(phi);coef=np.zeros(1<<k,dtype=np.int64)
    for fan in range(1,1<<m):
        mat=project([n*j for j in bits(fan)],n,phi)
        left=kernel(mat)
        d=n-(k-len(left))
        # If the syndrome lies in im(mat) the low space gains one dimension.
        # Number of new unordered independent two-planes is 2^(d-1)*(2^d-1).
        inc=((1<<d)*((1<<d)-1))//2
        for v in range(1<<len(left)):
            coef[mul(v,left)]+=inc<<(k-len(left))
    h=1
    while h<len(coef):
        M=coef.reshape(-1,2,h)
        a,b=M[:,0].copy(),M[:,1].copy()
        M[:,0],M[:,1]=a+b,a-b
        h*=2
    v=1+int(np.argmax(coef[1:]))
    pivot=v.bit_length()-1
    return [a^(phi[pivot] if v>>j&1 else 0) for j,a in enumerate(phi) if j!=pivot]
def grouped(rows,n,fans,stats):
    b=len(fans)
    phi=perp(rows,n*b)[:min(12,n-1)]
    # For rank 63 a one-equation extension can fit the same 32 paired
    # products while supplying many more interchangeable low planes.
    if len(phi)>1 and (n*b-len(phi))%2:
        phi=drop_equation(phi,n,b);stats['walsh_drops']+=1
    while True:
        S={};cols=[];pairs=[];spaces=[]
        for fan in range(1,1<<b):
            shift=[n*t for t in bits(fan)]
            mask=sum(1<<t for t in shift)
            K=perp(project(shift,n,phi),n)
            spaces.append((fan,mask,K))
        for single in (False,True):
            for fan,mask,K in spaces:
                while True:
                    T=S.copy();use=[]
                    for low in K:
                        if add(T,mask*low,1<<len(T)) is None:use.append(low)
                        if len(use)==2:break
                    if not use or (len(use)==1 and not single):break
                    S=T;cols.extend(mask*v for v in use)
                    pairs.append((mul(fan,fans),use[0],use[1] if len(use)>1 else 0))
                if len(S)==n*b-len(phi):break
        sol=[solve(S,y) for y in rows]
        if None not in sol:break
        if not phi:raise ValueError('failed empty annihilator')
        phi=drop_equation(phi,n,b);stats['walsh_drops']+=1
    stats['relations']+=len(phi)
    H=[0]*len(cols)
    for h,v in enumerate(sol):
        assert mul(v,cols)==rows[h]
        for j in bits(v):H[j]|=1<<h
    ptr=0;products=[]
    for fan,y,z in pairs:
        a=H[ptr];ptr+=1
        g=H[ptr] if z else 0;ptr+=int(bool(z))
        if not a:y=0
        if not g:z=0
        if y or z:products.append([y,a,z,g,fan])
    assert ptr==len(cols)
    return products
def col_terms(x,n,d):
    S={};lo=[];hi=[]
    for j in range(d):
        v=x>>(n*j)&((1<<n)-1)
        if add(S,v,1<<len(S)) is None:lo.append(v);hi.append(0)
        for k in bits(solve(S,v)):hi[k]|=1<<j
    return list(zip(lo,hi))
def load_meet():
    lib=ct.CDLL(str(Path('fast_meet.so').resolve()))
    fn=lib.hash_pairsearch
    P=ct.POINTER(ct.c_uint32);I=ct.c_int;A=ct.POINTER(I)
    fn.argtypes=[P,P,I,P,P,I,I,I,I,A,A];fn.restype=I
    return fn
def c4(mats,n,d,fans,fn,stats):
    """Alternative C-4 plan. Remove fixed rows via the earlier product span,
    then seek a common one- or two-dimensional nullspace in each small tail."""
    raw=[];pool=[]
    for j in range(0,len(mats),2):
        vs=mats[j:j+2]
        for k in range(min(d-1,max(0,(len(raw)-5)//n)),-1,-1):
            mask=(1<<(k*n))-1
            prev=[y&mask for y in raw]
            S=span(prev);ms=[solve(S,x&mask) for x in vs]
            if None not in ms:break
        free=kernel(prev)[:7]
        adj=[mul(z,raw)>>(k*n) for z in free]
        rest=[(y^mul(a,raw))>>(k*n) for y,a in zip(vs,ms)]
        if len(rest)==2 and free and 1<d-k<=n+1:
            def cols(x):
                return [sum((x>>(n*t+i)&1)<<t for t in range(d-k)) for i in range(n)]
            f=(ct.c_uint32*(len(free)*n))(*(v for x in adj for v in cols(x)))
            a,b=[(ct.c_uint32*n)(*cols(v)) for v in rest];p=ct.c_int(0);q=ct.c_int(0)
            for drop in (2,1):
                stats['meet_calls']+=1
                if fn(a,f,len(free),b,f,len(free),n,d-k,drop,ct.byref(p),ct.byref(q))==1:
                    for m,x in enumerate((p.value,q.value)):
                        alt=rest[m]^mul(x,adj)
                        if len(col_terms(alt,n,d-k))<len(col_terms(rest[m],n,d-k)):
                            ms[m]^=mul(x,free);rest[m]=alt;stats['meet_hits']+=1
                    break
        for l,v in enumerate(rest):
            for slot in bits(ms[l]):pool[slot][-1]^=fans[j+l]
            parts=col_terms(v,n,d-k)
            for h in range(0,len(parts),2):
                y,r=parts[h];z,g=parts[h+1] if h+1<len(parts) else (0,0)
                r<<=k;g<<=k
                raw.append(sum(((y if r>>bit&1 else 0)^(z if g>>bit&1 else 0))<<(bit*n) for bit in bits(r|g)))
                pool.append([y,r,z,g,fans[j+l]])
    return pool
def plan(A,n,fn,stats):
    # A has domain [high monomial, low monomial] and packed output words.
    d=len(A);width=max((int(v).bit_length() for v in A.flat),default=0)
    inputs=[];fans=[];S={}
    for m in range(width):
        y=int.from_bytes(np.packbits(((A.reshape(-1)>>m)&1).astype(np.uint8),bitorder='little').tobytes(),'little')
        if add(S,y,1<<len(S)) is None:inputs.append(y);fans.append(0)
        for k in bits(solve(S,y)):fans[k]|=1<<m
    if not inputs:return []
    out=[];blk=5 if n==15 else 6
    for j in range(0,len(inputs),blk):
        fs=fans[j:j+blk];ms=inputs[j:j+blk]
        rows=[sum(((v>>(n*h))&((1<<n)-1))<<(k*n) for k,v in enumerate(ms)) for h in range(d)]
        out+=grouped(rows,n,fs,stats)
    # A second construction uses tractable high slices and a C++ paired nullspace search.
    other=[]
    for i in range(0,d,n):
        length=min(n,d-i)
        matrices=[(x>>(n*i))&((1<<(n*length))-1) for x in inputs]
        for a,b,c,g,m in c4(matrices,n,length,fans,fn,stats):
            other.append([a,b<<i,c,g<<i,m])
    stats['grouped_ccx']+=len(out);stats['c4_ccx']+=len(other)
    if len(other)<len(out):out=other;stats['c4_wins']+=1
    check=np.zeros_like(A)
    for y,h,z,g,f in out:
        for a,r in ((y,h),(z,g)):
            for i in bits(a):
                for j in bits(r):check[j,i]^=np.uint64(f)
    assert np.array_equal(A,check)
    return out


