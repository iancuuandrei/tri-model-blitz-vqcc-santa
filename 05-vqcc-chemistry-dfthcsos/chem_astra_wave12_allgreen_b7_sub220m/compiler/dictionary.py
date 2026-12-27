# SPDX-License-Identifier: Apache-2.0
# Wave 11. Generalize #42 to variable word count, bit width, and high domain.
"""Six-word high-bank interpolation. Each pair has a common XOR fan."""
from linear import *
from rank import cols,reduce_basis
from itertools import combinations
import subprocess
from functools import lru_cache

def scatter(x,n):
    return sum(1<<(n*j) for j in bits(x))
def data(d,b,low):
    w=1<<low
    H=(len(d)+w-1)//w
    vals=cols(d,b)
    # Zero extend the partial bank. With a linear gauge the dependent
    # targets then obey all the same relations on the full rectangle.
    mask=(1<<(w-1))-1
    mix=[]
    for v in vals:
        banks=[]
        for i in range(H):
            x=(v^(v>>(w*i)))&((1<<w)-1)
            banks.append((x>>1)^(-(x&1)&mask))
        mix.append(sum(x<<(i*(w-1))for i,x in enumerate(banks)))
    ids,fan=reduce_basis(mix)
    rows=[sum(((mix[k]>>(i*(w-1)))&mask)<<(j*(w-1)) for j,k in enumerate(ids)) for i in range(H)]
    return rows,[sum(1<<j for j in f) for f in fan],vals
def check(rows,pairs,n):
    back=[0]*len(rows)
    for y,z,X,Y,s in pairs:
        m=scatter(s,n)
        for i in bits(X):back[i]^=y*m
        for i in bits(Y):back[i]^=z*m
    assert back==rows
def low3(rows,r,seed,m=7):
    """Sample cross-output dual spaces, optimize the final checks with Walsh scores."""
    n=r*m
    K=perp(rows,n);rng=Random(seed)
    if r<24 or len(K)<22:
        if r>=4:return balanced(rows,m,r,seed)
        return fallback(rows,m,r)
    size=min(56,len(K))
    sub=[];P={}
    while len(sub)<size:
        x=mul(rng.getrandbits(len(K)),K)
        if add(P,x,0) is None:sub.append(x)
    inp=[len(sub),r]+[sum(((x>>(j*m+i))&1)<<j for j in range(r)) for i in range(m) for x in sub]
    payload=(' '.join(map(str,inp))+'\n').encode()
    limit=r//2+2+(m-7)+int(m==8 and r%2==1)
    for cut in range(limit-((n-limit)&1),max(0,r//2-4),-2):
        start=min(cut-1,r//2-1)
        if cut>=size:continue
        bits_count=min(19 if m==8 and r%2==1 else 17,size-cut+1)
        out=subprocess.check_output([str(Path('planes.exe').resolve()),'2',str(bits_count),str(start),str(seed),str(cut),str(m)],input=payload)
        for line in out.decode().splitlines():
            values=list(map(int,line.split()))
            raw=values[2+cut-start:]
            assert len(raw)==3*values[1+cut-start]
            need=n-cut
            options=[(a,b,s,scatter(s,m))for a,b,s in zip(raw[::3],raw[1::3],raw[2::3])]
            if len(options)*2<need:continue
            if len(span([v*smask for a,b,s,smask in options for v in (a,b)]))<need:continue
            for _ in range(96):
                rng.shuffle(options)
                P={};keep=[]
                for a,b,s,smask in options:
                    D=P.copy()
                    if add(D,a*smask,1<<len(P)) is not None or add(D,b*smask,2<<len(P)) is not None:continue
                    P=D;keep.append((a,b,s))
                    if len(P)==need:break
                if len(P)!=need:continue
                h=[0]*need
                for i,x in enumerate(rows):
                    for j in bits(solve(P,x)):h[j]|=1<<i
                pairs=[(a,b,h[2*i],h[2*i+1],s)for i,(a,b,s) in enumerate(keep)]
                check(rows,pairs,m)
                return pairs
    return fallback(rows,m,r)

def balanced(rows,n,r,seed):
    # For nearly full row rank, two disjoint bases on each even
    # output block and a third on the remaining odd coordinate.
    rng=Random(seed)
    options=[]
    if n*r%2 or r<4:return fallback(rows,n,r)
    for attempt in range(60):
        keep=[];P={}
        for _ in range(2000):
            s=rng.randint(1,(1<<r)-1);m=scatter(s,n)
            a=rng.randint(1,(1<<n)-1);b=rng.randint(1,(1<<n)-1)
            D=P.copy()
            if add(D,a*m,1<<len(P)) is not None or add(D,b*m,2<<len(P)) is not None:continue
            P=D;keep.append((a,b,s))
            if len(P)==n*r:break
        if len(P)==n*r:
            h=[0]*(n*r)
            for i,x in enumerate(rows):
                for j in bits(solve(P,x)):h[j]|=1<<i
            out=[(a,b,h[2*i],h[2*i+1],s)for i,(a,b,s) in enumerate(keep)]
            check(rows,out,n)
            return out
    return fallback(rows,n,r)
def fallback(rows,n,r):
    fe=[]
    for k in range(r):
        X=[sum(((x>>(k*n+i))&1)<<j for j,x in enumerate(rows)) for i in range(n)]
        for i in range(0,n-1,2):fe.append((1<<i,1<<(i+1),X[i],X[i+1],1<<k))
        fe.append((1<<(n-1),0,X[-1],0,1<<k))
    check(rows,fe,n)
    return fe

@lru_cache(None)
def kernel4():
    fn=CDLL(str(Path('wide.dll').resolve())).block47
    fn.argtypes=[c_int,c_int,POINTER(c_uint64),POINTER(c_uint64),c_int,c_int,c_uint64,POINTER(c_uint64),c_int,POINTER(c_int)]
    return fn
def packed128(L):
    return (c_uint64*(2*len(L)))(*(x for v in L for x in (v&((1<<64)-1),v>>64)))
def block4(rows,r,rng):
    dim=15*r
    null=perp(rows,dim)
    N=min(len(null),14)
    if (dim-N)%2:N-=1
    if N<0:return fallback(rows,15,r)
    for d in range(N,-1,-2):
        extra=int(d<len(null))
        for tr in range(1 if d==len(null) else 3):
            rng.shuffle(null)
            p=(c_uint64*512)()
            stats=(c_int*4)()
            count=kernel4()(15,r,packed128(rows+[0]*(128-len(rows))),packed128(null[:d+extra]),d+extra,extra,rng.getrandbits(63),p,1,stats)
            if not count:continue
            out=[]
            for j in range(0,7*((dim-d)//2),7):
                s,y,z,l,h,a,b=p[j:j+7]
                out.append((y,z,l|(h<<64),a|(b<<64),s))
            check(rows,out,15)
            return out
    return fallback(rows,15,r)
def low4(rows,r,seed):
    assert len(rows)<=128
    groups=8 if len(rows)>93 else 7
    out=[]
    rng=Random(seed)
    k=0
    while k<r:
        n=min(r-k,groups)
        sub=[(x>>(15*k))&((1<<(15*n))-1) for x in rows]
        out.extend((a,b,x,y,s<<k) for a,b,x,y,s in block4(sub,n,rng))
        k+=n
    check(rows,out,15)
    return out
def plan(d,b,low,seed):
    rows,fans,vals=data(d,b,low)
    pairs=(low3 if low==3 else low4)(rows,len(fans),seed)
    # The two high factors must cross: (y+Y)(z+X) has mixed part yX+zY.
    return [(y<<1,z<<1,Y,X,mul(s,fans)) for y,z,X,Y,s in pairs],len(fans),vals

if __name__=='__main__':
    f=np.load(sys.argv[1]+'.npz')
    d=f['angle_words'][:,:6]
    for low in [3,4]:
        start=time.monotonic()
        pairs,r,vals=plan(d,int(f['brot']),low,717)
        print(low,len(d),r,len(pairs),time.monotonic()-start,flush=True)
