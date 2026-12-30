# SPDX-License-Identifier: Apache-2.0
"""Search derivative cofactors of RECOVER on the 113 actual carry addresses."""
from lift_phase import *
from verify_logic import run
from residue import carry_pair
from time_span import Lin
def pairs(n):
    for a in range(1,1<<n):
        for b in range(a+1,1<<n):
            if (a^b)>b:yield a,b
def table(h=None):
    if h is None:h=variant(6)
    p=np.unique(get()['P']).astype(I);t=p>>7;u=2*p+h[t+2048]
    c=(u>>8)-t;R=u>>8;z=(R^(R>>20))>>6
    code=z|((c&1)<<5)|(((u>>7)&1)<<6)
    idx,s,iv=np.unique(code,return_index=True,return_inverse=True)
    assert np.array_equal(c,c[s][iv])
    row={int(i):int(j) for i,j in zip(idx,c[s])}
    x=np.arange(64,dtype=I)
    X=[(x>>j)&1 for j in range(6)]
    aa,bb=run(carry_pair,dict(zip(carry_pair['inputs'],X)))
    Y=X[:]
    for g in carry_pair['gates']:
        a,b=[sum(Y[j]for j in g[k])&1 for k in ('left','right')]
        Y.append(a&b)
    support=[];target=[]
    for si in (0,1):
        ss=[i for i in row if i>>6==si]
        support.append(sum(1<<(i&63)for i in ss))
        target.append(sum(((row[i]>>1)&1)<<(i&63)for i in ss))
    A,B=map(pack,(aa,bb))
    assert not ((A^target[0])&support[0]) and not ((A^B^target[1])&support[1])
    return list(map(pack,Y)),A,B,support,target
def aff(X):
    C=[0]
    for x in X:C+=[v^x for v in C]
    return C
def reducer(X,m):
    L=Lin(64,True)
    for i,x in enumerate(X+[ALL]):L.add(x&m,i)
    spans=[(k,v) for k,(v,r)in sorted(L.b.items(),reverse=True)]
    def mod(x):
        x&=m
        for k,r in spans:
            if x>>(k-1)&1:x^=r
        return x
    return mod
ALL=2**64-1
def two_prod(X,m,goal):
    C=aff(X);red=reducer(X,m)
    target=red(goal);have={}
    n=len(X)
    for a,b in pairs(n):
        r=red(C[a]&C[b])
        if r^target in have:
            for i,j in have[r^target]:
                q=solve([k&m for k in X+[ALL]],(goal^(C[a]&C[b])^(C[i]&C[j]))&m)
                assert q is not None
                yield (i,j,a,b,q)
        if r:have.setdefault(r,[]).append((a,b))
def one(X,mask,goal):
    n=len(X);C=aff(X)
    for a in range(1,1<<n):
        x=C[a]
        s=solve([k&mask for k in X+[ALL]]+[x&k&mask for k in X],goal&mask)
        if s is not None:
            b=s>>(n+1)
            yield (s&((1<<(n+1))-1),a,b)
def nested(X,m,goal):
    n=len(X);C=aff(X+[ALL])
    for h in range(1,len(C)):
        sub=m&C[h]
        if not sub or sub==m:continue
        L=solve([k&(m^sub) for k in X+[ALL]],goal&(m^sub))
        if L is None:continue
        for p,a,b in one(X,sub,goal):
            yield L,h,p^L,a,b
def go():
    Y,A,B,M,T=table();R=Y[:8];C=aff(R+[ALL])
    report={}
    for i in (0,1):
        entries=list(two_prod(R,M[i],T[i]))
        print('side',i,'representations',len(entries),flush=True)
        choices={};hits=[]
        for a,b,j,k,c in entries:
            n0=C[a]&C[b];n1=C[j]&C[k];old=n0^n1^C[c]
            assert ((T[i]^old)&M[i])==0
            for z,m0,m1,m2,m3 in [(n0,a,b,j,k),(n1,j,k,a,b)]:
                choices[z,old]=(m0,m1,m2,m3,c)
        print('unique',len(choices),flush=True)
        for (z,old),defn in choices.items():
            term=next(nested(R+[z],M[i^1],T[i^1]^old),None)
            if term is not None:hits.append([defn,term])
        report[i]=dict(pairs=len(entries),unique=len(choices),hits=hits)
        print('hits',len(hits),hits[:1],flush=True)
    write('recover65',dict(rows=sum(t.bit_count()for t in M),exact=report))
if __name__=='__main__':go()
