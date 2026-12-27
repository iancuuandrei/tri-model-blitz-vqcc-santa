"""Construct verified restriction maps to three six-variable targets (GF16)."""
import safety
from pathlib import Path
from itertools import product, combinations
import collections,time
def mul(x,y):
    v=0
    while y:
        if y&1:v^=x
        x*=2;y>>=1
        if x&16:x^=19
    return v
def pw(x,n):
    r=1
    for _ in range(n):r=mul(r,x)
    return r
def span(B):
    a=[0]
    for b in B:a.extend([x^b for x in a])
    return a
def add(A,x):
    while x:
        k=x.bit_length()-1
        if k not in A:A[k]=x;return x
        x^=A[k]
    return 0
def red(A,x):
    for k in sorted(A,reverse=True):
        if x>>k&1:x^=A[k]
    return x
def basis(B):
    A={}
    for b in B:add(A,b)
    return A
def coords(n):
    return [sum(((x>>j)&1)<<x for x in range(1<<n)) for j in range(n)]
def planes(n):
    return [(x,y) for x,y in combinations(range(1,1<<n),2) if x^y>y]
def act(f,P):
    return sum(((f>>a)&1)<<i for i,a in enumerate(P))
def catalog(kind):
    pairs=[((i&7,i>>3) if kind==0 else ((i&3) if kind==1 else (0,1,6,7)[i&3],i>>2))for i in range(64)]
    F=[sum((mul(x,y)>>j&1)<<i for i,(x,y) in enumerate(pairs))for j in range(4)]
    A=basis(coords(6)+F)
    assert len(A)==10
    sets=[]
    for l in Path(f'solutions{kind}.txt').read_text().splitlines():
        p,q=map(lambda z:int(z,16),l.split())
        assert red(A,p)==p and red(A,q)==q and p<q and p!=0
        sets.append((p,q,p^q))
    return pairs,F,sets
C=[catalog(k) for k in range(3)]
X=coords(7)
F=[sum((mul(i&7,i>>3)>>j&1)<<i for i in range(128))for j in range(4)]
L=span(X)
A=basis(X+F)
def reps():
    # y -> c*x + d*y, together with Frobenius and rescaling of x
    gs=[]
    for e,a in product([1,2,4,8],range(1,16)):
        if any(mul(a,pw(i,e))>=8 for i in range(8)):continue
        for c,d in product(range(16),range(1,16)):
            T=span([mul(a,pw(1<<i,e))|mul(c,pw(1<<i,e))<<3 for i in range(3)]+[mul(d,pw(1<<i,e))<<3 for i in range(4)])
            assert len(set(T))==128 and max(T)==127
            assert all(not red(A,act(f,T))for f in F)
            gs.append(T)
    assert len(gs)==960
    seen=set()
    for a,b in planes(7):
        g=L[a]&L[b]
        if red(basis(X),g) in seen:continue
        orb=set(red(basis(X),act(g,t))for t in gs)
        seen|=orb
        yield a,b,len(orb),[t for t in gs if not red(basis(X),act(g,t)^g)]
    assert len(seen)==2667
def restriction(l):
    # Return an explicit parametrization of ker(l) by one of the catalog inputs.
    if l>=8:
        d=next(x for x in range(1,16) if all((mul(x,y)&(l>>3)).bit_count()%2==0 for y in range(8)))
        c=next(x for x in range(16) if all(((mul(x,y)<<3|y)&l).bit_count()%2==0 for y in range(8)))
        k=0
        T=[x|((mul(c,x)^mul(d,y))<<3)for x,y in C[0][0]]
    else:
        def choices():
            for k,e,a in product([1,2],[1,2,4,8],range(1,16)):
                T=[mul(a,pw(x,e))|(pw(y,e)<<3)for x,y in C[k][0]]
                if all(mul(a,pw(x,e))<8 and (t&l).bit_count()%2==0 for (x,y),t in zip(C[k][0],T)):
                    yield k,T
        k,T=next(choices())
    assert len(set(T))==64 and T==span([T[1<<i] for i in range(6)]) and all((v&l).bit_count()%2==0 for v in T)
    A=basis(coords(6)+C[k][1])
    assert len(basis([act(f,T)for f in F]+coords(6)))==10
    assert all(not red(A,act(f,T))for f in F)
    return k,T
def prepare():
    rr=list(reps());print('first gate orbit sizes',[(a,b,k,len(g)) for a,b,k,g in rr])
    with open('sections7.dat','w') as f:
        for B in (X,F):print(*(f'{x&((1<<64)-1):x} {x>>64:x}'for x in B),file=f)
        for k in range(3):print(*(f'{x:x}'for x in coords(6)+C[k][1]),file=f)
        print(len(rr),file=f)
        for a,b,sz,group in rr:
            print(a,b,sz,len(group),file=f)
            assert len(group)*sz==960
            for g in group:print(*g,file=f)
            for l in (a,b,a^b):
                k,T=restriction(l)
                print(k,l&-l,*T,file=f)
if __name__=='__main__':prepare()
