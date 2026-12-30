# SPDX-License-Identifier: Apache-2.0
"""Word-level transfer of one quadratic tower extension (64 or 8).
A monic D and numerator N are the only data at the input, no support oracle.
No quantum resource or HMR simulation. Run via guarded check.py.
"""
from functools import lru_cache

MOD = 0x1053
ONE = (1,)
ZERO = ()
def plain(a,b):
    v=0
    while b:
        if b&1:v ^= a
        b >>= 1
        a=(a<<1) ^ (MOD if a&2048 else 0)
    return v
EXP=[1]
for _ in range(4094):EXP.append(plain(EXP[-1],2))
assert len(set(EXP))==4095 and plain(EXP[-1],2)==1
LOG=[0]*4096
for j,u in enumerate(EXP):LOG[u]=j
EXP+=EXP
def mul(a,b):
    return EXP[LOG[a]+LOG[b]] if a and b else 0
def inv(a):
    assert a
    return EXP[4095-LOG[a]]
def power(a,k):
    assert k>=0
    return EXP[LOG[a]*k%4095] if a else int(k==0)

# Derive the same public basis by the constraints in chair/tower.py.
alpha=next(x for x in range(1,4096) if power(x,3)^x^1==0)
beta=next(x for x in range(1,4096) if power(x,64)==x and power(x,8)!=x)
gamma=12
BASIS=[mul(u,power(alpha,i)) for u in (1,beta,gamma,mul(beta,gamma)) for i in range(3)]
ELEM=[0]
for b in BASIS:ELEM.extend([x^b for x in ELEM])
assert len(set(ELEM))==4096
COORD=[0]*4096
for i,val in enumerate(ELEM):COORD[val]=i
def field(q):
    assert q in (8,64)
    e=gamma if q==64 else beta
    delta=power(e,q)^e
    assert delta and power(delta,q)==delta
    return e,delta
@lru_cache(None)
def steps(q):
    out=[]
    for b in BASIS[:q.bit_length()-1]:
        a=b
        for y in out:a=mul(a,a^y)
        assert a
        out.append(a)
    return tuple(out)

def trim(p):
    j=len(p)
    while j and p[j-1]==0:j-=1
    return tuple(p[:j])
def coef(p,j):
    return p[j] if j<len(p) else 0
def plus(p,q):
    if len(p)<len(q):p,q=q,p
    a=list(p)
    for i,x in enumerate(q):a[i]^=x
    return trim(a)
def scale(p,k):
    if not k:return ZERO
    return tuple(mul(c,k) for c in p)
def prod(p,q):
    if not p or not q:return ZERO
    a=[0]*(len(p)+len(q)-1)
    for i,x in enumerate(p):
        if x:
            t=LOG[x]
            for j,y in enumerate(q):
                if y:a[i+j]^=EXP[t+LOG[y]]
    return trim(a)
def square(p):
    if not p:return ZERO
    a=[0]*(2*len(p)-1)
    for i,x in enumerate(p):a[2*i]=mul(x,x)
    return tuple(a)
def exact(p,q):
    assert q[-1]==1
    a=list(p);b=[0]*max(0,len(p)-len(q)+1)
    for j in reversed(range(len(b))):
        y=b[j]=a[j+len(q)-1]
        if y:
            for i,z in enumerate(q):a[j+i]^=mul(y,z)
    assert not any(a), 'nonzero remainder'
    return trim(b)
def hasse(p,x,j):
    # Coefficient of Z^j in p(x+Z), by Lucas in characteristic two.
    v=0
    for i in range(j,len(p)):
        if i&j==j:v^=mul(p[i],power(x,i-j))
    return v
def translate(p,x):
    return tuple(hasse(p,x,i) for i in range(len(p)))
def dual_sum(d,n,e,f):
    return prod(d,e),plus(prod(n,e),prod(f,d))
def join(nodes,g):
    d,n=ONE,ZERO
    for u,a,b in nodes:
        c=mul(g,u)
        d,n=dual_sum(d,n,translate(a,c),translate(b,c))
    return d,n

def expand(p,eta):
    # Write p(X)=A(W)+X B(W), W=X^2+eta X. All maps here are linear.
    a=b=ZERO
    for z in reversed(p):a,b=trim((z,)+b),plus(a,scale(b,eta))
    return a,b

def fold(a,b,eta):
    # jth list entry is the coefficient of t^j, itself a polynomial in X.
    ab=[expand(p,eta) for p in a]
    cd=[expand(p,eta) for p in b]
    aa=[];bb=[]
    for j in range(len(ab)):
        w=ZERO
        for i in range(j+1):w=plus(w,prod(ab[i][0],ab[j-i][1]))
        w=scale(w,eta)
        if j%2==0:
            s,v=ab[j//2]
            w=plus(w,plus(square(s),trim((0,)+square(v))))
        aa.append(w)
    for j in range(len(cd)):
        w=ZERO
        for i in range(j+1):
            u,v=ab[i]
            c,d=cd[j-i]
            w=plus(w,plus(prod(u,d),prod(c,v)))
        bb.append(scale(w,eta))
    return aa,bb

def project(d,n,q,h):
    """Compute J0 [through h] and J1 [through h-1] by deformed additive norms.
    n=None is for the denominator-only recursive call on high coordinates.
    """
    r=len(d)-1
    assert d[-1]==1 and (n is None or len(n)<=r) and 0<=h<=r
    _,delta=field(q)
    def init(p,j,k):
        c=power(delta,j+k)
        return trim([mul(v,c) if (r-i)&j==j else 0 for i,v in enumerate(p)])
    a=[init(d,j,0) for j in range(h+1)]
    b=[init(n,j,1) for j in range(h)] if n is not None else []
    for eta in steps(q):a,b=fold(a,b,eta)
    powers=[power(inv(delta),r-i) for i in range(r+1)]
    def norm(cols):
        return [tuple(mul(v,powers[i]) for i,v in enumerate(p)) for p in cols]
    return norm(a),norm(b)

def terminal(d):
    # Only the eight elements of the smallest field are ever tested.
    assert d[-1]==1 and all(COORD[y]<8 for y in d)
    result=[]
    for x in ELEM[:8]:
        m=next(j for j in range(len(d)) if hasse(d,x,j))
        if m:result.append((x,m))
    assert sum(m for _,m in result)==len(d)-1
    return result

def multiplicities(f,q,log):
    if q==8:return terminal(f)
    # Split the high F64 polynomial by the same transfer on F64/F8.
    # It may have repeated nonzero roots even though the original D does not.
    groups=separate(f,None,8,log)
    out=[]
    for w,a,_ in groups:
        for y,m in terminal(a):
            out.append((y^mul(beta,w),m))
    assert all(0<=COORD[x]<64 for x,_ in out)
    assert sum(m for _,m in out)==len(f)-1
    return out

def diagonal(a,b,u,m):
    """Recover the *untranslated* child from the diagonal jets of total orders m,m-1."""
    lead=hasse(a[0],u,m)
    assert lead
    k=inv(lead)
    l=scale(trim([hasse(a[m-i],u,i) for i in range(m+1)]),k)
    v=scale(trim([hasse(b[m-1-i],u,i) for i in range(m)]),k) if b else ZERO
    assert l[-1]==1 and len(l)==m+1 and len(v)<=m
    return l,v

def separate(d,n,q,log):
    """Return ordered (high, low monic, translated numerator) triples."""
    r=len(d)-1
    if r==0:
        assert d==ONE and not n
        return []
    e,_=field(q)
    assert all(COORD[v]<q*q for v in d)
    f=project(d,None,q,0)[0][0]
    assert len(f)==r+1 and f[-1]==1 and all(COORD[v]<q for v in f)
    occ=multiplicities(f,q,log)
    assert occ==sorted(occ,key=lambda v:COORD[v[0]])
    pivot,mm=max(occ,key=lambda v:v[1]) # first in tower order on ties
    h=max((m for u,m in occ if u!=pivot),default=0)
    assert 2*h<=r
    log.append((q,r,h,len(occ),n is not None))
    a,b=project(d,n,q,h) if h else ([f],[])
    assert a[0]==f
    known={}
    c,k=ONE,ZERO
    for u,m in occ:
        if u==pivot:continue
        l,v=diagonal(a,b,u,m)
        known[u]=l,v
        c,k=dual_sum(c,k,l,v)
    # Product rule for the one omitted block. No inversion of a derivative.
    l=exact(d,c)
    v=exact(plus(n,prod(l,k)),c) if n is not None else ZERO
    assert len(l)==mm+1 and len(v)<=mm
    known[pivot]=l,v
    groups=[]
    for u,m in occ:
        p=mul(e,u)
        l,v=known[u]
        z=translate(l,p)
        assert all(COORD[t]<q for t in z) and len(z)==m+1
        groups.append((u,z,translate(v,p)))
    assert join(groups,e)==(d,n if n is not None else ZERO)
    return groups

def to6(d,n,log):
    return [(COORD[u]<<6,l,v) for u,l,v in separate(d,n,64,log)]
def to9(groups,log):
    return [(p^(COORD[w]<<3),d,n) for p,l,v in groups for w,d,n in separate(l,v,8,log)]
def encode(groups,h):
    # Outputs are the two simultaneous 35-word arrays in chair/tower.cpp.
    x=[];y=[];prev=-1
    for p,d,n in groups:
        assert p>prev and p%(1<<(12-h))==0
        prev=p
        for j,c in enumerate(d[:-1]):
            assert COORD[c]<(1<<(12-h))
            x.append(p^COORD[c]);y.append(COORD[coef(n,j)])
    return tuple(x+y)
def decode(row,h):
    r=len(row)//2
    mask=(1<<(12-h))-1
    groups=[]
    i=0
    while i<r:
        p=int(row[i])&~mask
        j=i+1
        while j<r and int(row[j])&~mask==p:j+=1
        d=tuple(ELEM[int(w)&mask] for w in row[i:j])+(1,)
        n=trim([ELEM[int(w)] for w in row[r+i:r+j]])
        groups.append((p,d,n));i=j
    assert encode(groups,h)==tuple(row)
    return groups
def reverse9(row):
    # Use only the h=9 row, including its repeated tags.
    by6={}
    for p,l,v in decode(row,9):
        by6.setdefault(p&~63,[]).append((ELEM[(p>>3)&7],l,v))
    return [(p,*join(part,beta)) for p,part in by6.items()]
def reverse6(row):
    return join([(ELEM[p>>6],l,v) for p,l,v in decode(row,6)],gamma)
def root_pair(groups):
    left=[];right=[]
    for p,l,v in groups:
        (right if p&2048 else left).append((ELEM[p>>6],l,v))
    return join(left,gamma),join(right,gamma)
