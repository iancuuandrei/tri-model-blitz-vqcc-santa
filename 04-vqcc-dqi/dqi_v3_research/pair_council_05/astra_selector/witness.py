# SPDX-License-Identifier: Apache-2.0
"""Fixed-A,B witnesses on the field and the split-locator promise of Council 5."""
from collections import defaultdict
from random import Random
from hashlib import sha256
import json

def x2(a):
    return (a<<1) ^ (0x1053 if a>>11 else 0)

E=[1]
for _ in range(4094):E.append(x2(E[-1]))
assert len(set(E))==4095 and x2(E[-1])==1
L=[-1]*4096
for j,x in enumerate(E):L[x]=j
E=E+E
def mul(x,y):
    return E[L[x]+L[y]] if x and y else 0
def div(x,y):
    assert y
    return E[4095+L[x]-L[y]] if x else 0
def power(x,n):
    return E[(L[x]*n)%4095] if x else int(n==0)
AS={w^mul(w,w):w for w in range(4096)}
assert len(AS)==2048
def polynomial(t):
    p=[1]
    for x in t:
        p=[u^mul(v,x) for u,v in zip([0]+p,p+[0])]
    return p

def quad(s,p):
    if not s:return None
    d=div(p,mul(s,s))
    if d not in AS:return None
    x=mul(s,AS[d])
    return x,x^s

def quotient(D,s,p):
    w=D.copy()
    for i in range(len(w)-1,1,-1):
        a=w[i]
        w[i-1]^=mul(a,s)
        w[i-2]^=mul(a,p)
    return w[2:],w[:2]

def packed(v):
    w=0
    for a in v[::-1]:w=(w<<12)^a
    return w

def add(piv,x):
    while x:
        k=x.bit_length()-1
        if k not in piv:
            piv[k]=x
            return 1
        x^=piv[k]
    return 0

def spaces():
    F=tuple(sorted([0]+E[:4095:65]))
    span={0}
    basis=[]
    for y in F:
        if y not in span:
            basis.append(y)
            span=span.union(z^y for z in span)
    assert len(basis)==6 and span==set(F)
    U=defaultdict(list)
    for x in range(1,4096):U[power(x,5)].append(x)
    assert len(U)==819 and all(len(v)==5 for v in U.values())
    cubes=[]
    for j in range(13):
        vals=[mul(E[5*j],w) for w in F]
        rows=[(v,U[v][:2]) for v in vals if v]
        forbidden=set(z for v in vals if v for z in U[v])
        assert len(rows)==63 and len(forbidden)==315
        cubes.append((rows,forbidden))
    assert len(set.union(*(u for _,u in cubes)))==4095
    return cubes

def makeQ(r,rng,bad,lo):
    # Q has r-5 distinct nonzero roots, top two nonmonic coefficients both 0.
    # Reject collisions with ALL mobile roots. Sample from the chosen numeric tail.
    for _ in range(160):
        fixed=rng.sample(range(lo,4096),r-7)
        if not bad.isdisjoint(fixed): continue
        a=b=0
        for z in fixed:b^=mul(a,z);a^=z
        pair=quad(a,b^mul(a,a))
        if pair is None:continue
        u,v=pair
        if min(u,v)<lo or u in fixed or v in fixed or u in bad or v in bad:continue
        f=sorted(fixed+[u,v])
        assert len(set(f))==r-5 and f[0]>0
        return f
    return None

def mixed(r,trials,cubes):
    assert r>=9
    rng=Random(353500+r)
    piv={key:{} for key in ('AB','SP','C','ER','SP_ER')}
    cap={'AB':24,'SP':24,'C':12*(r-2),'ER':12*(r-3),'SP_ER':12*(r-2)}
    count=0
    dig=sha256()
    for trial in range(trials):
        idx=rng.randrange(13)
        rows,bad=cubes[idx]
        lo=rng.choice([1,1,1,64,256,512,1024,1800,2048,2048,2500,3000,3500])
        f=makeQ(r,rng,bad,lo)
        if f is None:continue
        Q=polynomial(f)
        assert Q[-3:]==[0,0,1] and not bad.intersection(f)
        # lambda=0 gives five zeros. Neither division uses a denominator.
        A=B=S=P=C=ER=0
        for lam,fst in [(0,[0,0])]+rows:
            a,b=sorted(fst+f[:2])[:2]
            s,p=a^b,mul(a,b)
            D=[0]*5+Q
            for i,z in enumerate(Q):D[i]^=mul(lam,z)
            assert D[-3:]==[0,0,1]
            c,z=quotient(D,s,p)
            assert z==[0,0]
            e,h=quotient(c,s,p)
            assert e[-1]==1 and e[-2]==0 and e[-3]==mul(s,s)
            assert c[-2]==s and c[-3]==p^mul(s,s)
            A^=a; B^=b; S^=s; P^=p; C^=packed(c[:-1]); ER^=packed(h+e[:-1])
        values=dict(AB=A|(B<<12),SP=S|(P<<12),C=C,ER=ER,SP_ER=(ER<<24)|(P<<12)|S)
        for k,v in values.items():add(piv[k],v)
        count+=1
        dig.update(json.dumps([idx,f,*values.values()],separators=(',',':')).encode())
        if all(len(piv[k])>=cap[k]-(k=='AB') for k in piv):break
    return dict(r=r,cubes=count,values=64*count,rank_mod_5={k:len(v) for k,v in piv.items()},
                dimensions_after_obvious_relations=cap,stream_sha256=dig.hexdigest())

def impulse(r):
    # Rank modulo affine functions on three variable-root families.
    nA=4096-r; nB=4097-r; nH=4098-r
    return dict(r=r,nA=nA,nB=nB,nH=nH,AB=nA+nB-26,ABH=nA+nB+nH-39,
                ABblocks4=(2*(nA+nB)+2)//3-26,
                ABblocks5=(3*(nA+nB)+4)//5-26)

def chain(r):
    # Explicit non-involution in the mixed coordinates, with k=3 and k=5.
    assert r>=7
    a,b,c=[[0]*r for _ in range(3)]
    a[r-3]=b[r-5]=c[r-7]=1
    for t,D,C in [(3,a,b),(5,b,c)]:
        T=sorted(E[j*4095//t] for j in range(t))
        assert polynomial([0]*(r-t)+T)==D+[1]
        assert D[:2]==[0,0] and D[-2:]==[0,0]
        assert D[2:]==C[:-2] and C[-2:]==D[-2:]
    assert a!=c
    return dict(r=r,from_exponent=r-3,through_exponent=r-5,to_exponent=r-7)

def certificate():
    cubes=spaces()
    return dict(mixed=[mixed(r,1100,cubes) for r in (35,33)],
                involution_counterexample=[chain(r) for r in range(35,6,-2)],
                emissions=[impulse(r) for r in range(35,4,-2)])

