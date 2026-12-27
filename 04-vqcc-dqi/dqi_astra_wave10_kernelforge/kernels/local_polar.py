# SPDX-License-Identifier: Apache-2.0
"""All rank-two alternating forms for the 6-by-3 residual problem."""
from span import root,basis,rank,projected,power,xor
from collections import Counter,defaultdict
from itertools import combinations
def coordinates(C):
    d={}
    for u in C:
        x=u;i=0
        while x:
            m=power(x)
            if m not in d:d[m]=(x,(1<<len(d))^i);break
            a,b=d[m];x^=a;i^=b
    def f(x):
        i=0
        while x:
            a,b=d[power(x)];x^=a;i^=b
        return i
    return f
def wedge(x,y):
    return sum((y&((1<<i)-1))<<(i*(i-1)//2) for i in range(9) if x>>i&1)^sum((x&((1<<i)-1))<<(i*(i-1)//2) for i in range(9) if y>>i&1)
def setup():
    t=[tuple(map(int,l.split())) for l in (root/'kernels/seeds/wr0.dat').read_text().splitlines()]
    v=[t[i] for i in [20,26,27,48,49,51,53,54,57,58,60,61]]
    A=coordinates(a for a,b,w in v);B=coordinates(b for a,b,w in v)
    target=[xor(wedge(A(a),B(b)<<6) for a,b,w in v if w>>i&1) for i in range(24)]
    D=basis(target)[0]
    features=[wedge(x,y) for x,y in combinations(range(1,512),2) if x^y>y]
    H=defaultdict(list)
    for k,v in zip(projected(features,D),features):H[k].append(v)
    print(len(D),len(features),len(H.get(0,[])),Counter(map(len,H.values())))
    pure=sum(wedge(1<<i,1<<j) for i,j in combinations(range(9),2) if (i<6)==(j<6))
    M=basis(k for k in H if len(H[k])>=2)[0]
    assert len(M)==10 and not H.get(0)
    print("mixed multi",sum(1 for k in H if len(H[k])>=2 and k&pure))
    S={k:H[k] for k,r in zip(H,projected(H,M)) if not r}
    print('single',Counter((len(v),rank(v)) for v in S.values()))
    print('pairs',Counter(rank(S[x]+S[y]+S.get(x^y,[])) for x,y in combinations(S,2) if x^y>max(x,y) or x^y not in S))
    return H,S,pure,D
def check():
    H,S,pure,D=setup()
    coord=coordinates(k for k in S)
    with (root/'receipts/multiple.tsv').open('w') as f:
        for x,V in S.items():
            for v in V:print(coord(x),v,file=f)
    others=set(H)-set(S)
    nplanes=hits=0
    for a,b in combinations(S,2):
        c=a^b
        if c<=max(a,b) and c in S:continue
        rows=S[a]+S[b]+S.get(c,[])
        if rank(rows)<7:continue
        nplanes+=1
        for x in others:
            if x<(x^a) and x<(x^b) and x<(x^c) and (x^a) in others and (x^b) in others and (x^c) in others:
                hits+=1
                trial=rows+H[x]+H[x^a]+H[x^b]+H[x^c]
                assert rank(trial)<11,(a,b,c,x)
    print('intersection 2',nplanes,hits)
    for x,V in S.items():
        if rank(V)<5:continue
        pairs=[a for a in others if a<(a^x) and (a^x) in others]
        hits=0
        for a,b in combinations(pairs,2):
            c=a^b
            if c in S:continue
            if c not in others and (c^x) not in others:continue
            rows=V+H[a]+H[a^x]+H[b]+H[b^x]+H.get(c,[])+H.get(c^x,[])
            if len(rows)<11:continue
            hits+=1
            assert rank(rows)<11,(a,b,x)
        print('intersection 1',x,len(V),len(pairs),hits)
if __name__=='__main__':check()