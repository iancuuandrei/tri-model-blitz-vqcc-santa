# SPDX-License-Identifier: Apache-2.0
"""A raw table is the only solver input. Here each column is a bank bitset
with h=0 subtracted and the 76th coordinate reserved for the partial bank.
"""
from linear import *
from support38 import fmt
from itertools import combinations
from functools import lru_cache

U=(1<<75)-1
ALL76=U*2+1
def odd(x):return x.bit_count()&1
def lift(h):return sum(65535<<(16*i)for i in bits(h))&ALL
def low(x):return x*sum(1<<(16*h) for h in range(77))&ALL
def delta(p):return low(1<<p)
def compress(v):return sum((v>>(16*h)&1)<<h for h in range(77))
ADDR=[pack((np.arange(A)>>i)&1)for i in range(11)]
HB=[compress(x)>>1 for x in ADDR[4:]]
LBL=[delta(i) for i in range(1,16)]
def row(v,i):
    a=compress(v>>i)
    return ((a>>1)^(-(a&1)))&ALL76
class Dataset:
    def __init__(self,w,k,dead=None):
        self.k=k
        self.t=targets(w,k)
        self.p=[row(x,0) for x in self.t]
        self.X=[[(row(x,j)^p)&U for j in range(1,16)] for p,x in zip(self.p,self.t)]
        self.J=[];self.F=[];S={}
        for i,col in enumerate(self.X):
            m=add(S,sum(x<<(j*75) for j,x in enumerate(col)),1<<len(S))
            if m is None:self.J.append(i);self.F.append(1<<i)
            else:
                for t in bits(m^(1<<len(S))):self.F[t]|=1<<i
        self.b=len(self.J)
        R=HB.copy()
        for i,x in enumerate(self.t):
            for l in range(3):
                r=row(x,l)
                for j,f in zip(self.J,self.F):
                    if (f>>i)&1:r^=self.p[j]
                R.append(r)
        self.K=perp(R,76)
        self.holes=[]
        for f in self.F:
            valid=ALL if dead is not None else 0
            for i in bits(f):
                if i%7<2:valid=0
                if valid:valid&=pack(dead[:,k*5+i//7])
            self.holes.append(list(bits(valid)))
    def parity(self,rng):
        if not any(x>>75 for x in self.K):return 0
        while True:
            x=mul(rng.getrandbits(len(self.K)),self.K)
            if x>>75:return x
def words128(L):return (c_uint64*(2*len(L)))(*(x for v in L for x in (v&((1<<64)-1),v>>64)))
@lru_cache(None)
def native():
    fn=CDLL(str(Path('walsh.dll').resolve())).block47
    fn.argtypes=[c_int,c_int,POINTER(c_uint64),POINTER(c_uint64),c_int,c_int,c_uint64,POINTER(c_uint64),c_int,POINTER(c_int)]
    return fn
def pairs(rows,n,b,V,rng,count=180,dmax=None):
    if dmax is None:dmax=n-1
    N=n*b;K=perp(rows,N);rank=N-len(K)
    base=max(rank,N-dmax);target=base+(base%2)
    if len(K)>N-target+1:
        rng.shuffle(K)
        K=K[:N-target+1]
    d=len(K);extra=d+target-N
    assert 0<=extra<=1 and d<=19
    table=(c_uint64*(count*512))()
    stats=(c_int*4)()
    m=native()(n,b,words128(rows),words128(K),d,extra,rng.getrandbits(63),table,count,stats)
    for it in range(m):
        start=512*it
        terms=[];syndrome=0
        for j in range(start,start+target//2*7,7):
            s,y,z,h0,h1,g0,g1=table[j:j+7]
            h,g=h0|(h1<<64),g0|(g1<<64)
            if odd(h&g&V):syndrome^=s
            terms.append((y,z,h,g,s))
        yield terms,syndrome,dict(rank=rank,checks=N-target,extension=extra,walsh=list(stats),cover=it)
def transpose(L):
    n=len(L)
    return [sum((x>>i&1)<<j for j,x in enumerate(L)) for i in range(75)]
def matrix(t,n=15):
    y,z,h,g,f=t
    return [((h if y>>i&1 else 0)^(g if z>>i&1 else 0))&U for i in range(n)]
def verify_matrix(ts,cols,V,need):
    left=[0]*len(cols)
    for y,z,h,g,s in ts:
        assert not odd(h&V) and not odd(g&V)
        if odd(h&g&V):need^=s
        for j in bits(s):left[j]^=sum(v<<(i*75)for i,v in enumerate(matrix([y,z,h,g,s],len(cols[j]))))
    assert not need and left==[sum(v<<(i*75)for i,v in enumerate(x)) for x in cols]
def plain(X,V,need,rng,n=15):
    b=len(X)
    rows=transpose([x for col in X for x in col])
    rows.append(mul(V&U,rows))
    for terms,d,meta in pairs(rows,n,b,V,rng,dmax=14 if n==15 else n-1):
        if d==need:
            verify_matrix(terms,X,V,need)
            return terms,meta
def trial(k):
    z=np.load('inherited/guarded.npz')
    t=Dataset(z['angle_words'],k,deadmask(z['angle_words'],z['tree_edges']))
    r=Random(6619*k);V=t.parity(r)
    print(k,t.b,len(t.K),hex(V),flush=True)
    stats=[]
    for it in range(15):
        sel=r.sample(t.J,6)
        c=plain([t.X[j]for j in sel],V,sum(odd(V&t.p[j])<<i for i,j in enumerate(sel)),r)
        if c:stats.append((it,len(c[0]),c[1]))
    print(stats[:4],len(stats),flush=True)
if __name__=='__main__':
    for k in [2,3]:trial(k)
