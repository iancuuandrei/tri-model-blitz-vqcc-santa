# SPDX-License-Identifier: Apache-2.0
"""Retiming the 3|8 planes. Keep the surviving quadratic subspace dynamically."""
from banks import *
from itertools import combinations
GENERIC=[0,1,5,7,11]
qbase={128:ALLH,**dict(enumerate(FREE[1:],3))}
low={0:170,1:204,2:240,46:136,47:160,48:192,49:128}
Lspan={}
for j,x in low.items():add(Lspan,x,1<<j)
quad=[x&y for x,y in combinations(FREE[1:],2)]
def closure(X):
    return X+[x&y for x,y in combinations(X[1:],2)]
def inter(X,Y):
    S=span(X);out=[]
    for y in Y:
        z=add(S,y,0)
        if z:out.append(mul(z,X))
    return out
def chain(H):
    L=FREE.copy();S=span(L)
    while len(L)<len(H):
        start=len(L)
        for x in inter(H,closure(L)):
            if add(S,x,1) is None:L.append(x)
        if start==len(L):break
    return L[9:]
def choose_phi(H,fut,priority):
    # Choose the annihilator of the longest possible prefix of future needs.
    # Of the projected quadratics preserve all that fit in that hyperplane.
    S=span(FREE)
    T=span(H)
    for x in fut+priority:
        a=len(S);b=len(T)
        if b==a+1 and solve(T,x) is not None:
            if solve(S,x) is None:continue
        else:
            add(S,x,0);add(T,x,0)
    for x in H:
        if solve(S,x) is None:
            # One linear coordinate of this reduced vector is a dual witness.
            while x.bit_length()-1 in S:x^=S[x.bit_length()-1][0]
            m=x.bit_length()-1
            phi=1<<m
            for j in sorted(S):
                if j>m and (S[j][0]&phi).bit_count()%2:phi^=1<<j
            return phi
    raise ValueError('releasing a live direction')

def read_prefix(path):
    q=qbase.copy(); out=[]
    def hv(a):return reduce(xor,(q[128 if t=='~' else int(t)] for t in a))
    for line in Path(path).read_text().splitlines():
        p=line.split()
        if not p or p[0] not in ('s','c','m'):continue
        op=p[0];t=int(p[1])
        if op=='s':
            if 11<=t<46:
                if len(q)>9:break
                continue
            if t>=50:
                j=p.index('*')
                q[t]=hv(p[3:j])&hv(p[j+1:])
                out.append([line,t,q[t]])
                continue
        elif op=='c':
            qs=[int(x) for x in p[3:] if int(x)>=50]
            if not qs:continue
            for j in qs:q[j]^=q[t]
            line='c '+str(t)+' > '+' '.join(map(str,qs))
        else:q.pop(t)
        out.append([line,None,None])
    return q,out

def fmt(a,b,t,fan=0):
    if not (a&~b&((1<<128)-1)):a,b=b,a
    x=next(bits(a&~b));y=next(bits(b))
    def form(q,m):
        assert q<128
        return ' '.join(map(str,[q,*('~' if i==128 else i for i in bits(m^(1<<q)))]))
    return 's '+str(t)+' = '+form(x,a)+' * '+form(y,b)+(' > '+' '.join(map(str,bits(fan))) if fan else '')
def measure(q,t):
    v=q.pop(t)
    S={}; terms=[]
    for j,x in q.items():
        add(S,x,1<<len(terms));terms.append(str(j) if j!=128 else '~')
    for j,k in combinations([a for a in q if a!=128],2):
        add(S,q[j]&q[k],1<<len(terms));terms.append(f'{j}.{k}')
        if len(S)==153:break
    fix=solve(S,v)
    assert fix!=None
    return 'm '+str(t)+' = '+' '.join(terms[i] for i in bits(fix))

def new_and(q,target,rng):
    W=list(q.values()); sz=len(W)
    S=span(W)
    for i in range(500):
        mask=rng.getrandbits(sz)&~1; x=mul(mask,W)
        T=S.copy()
        for u,w in enumerate(W):
            add(T,x&w,1<<(sz+u))
        c=solve(T,target)
        if c is not None:
            n=c>>sz
            return sum(1<<list(q)[j] for j in bits(mask)), sum(1<<list(q)[j] for j in bits(n)),x&mul(n,W)
    raise RuntimeError('missing high direction')
def linear_lookup(q,x):
    S={}
    for i,v in q.items():add(S,v,1<<i)
    return solve(S,x)
