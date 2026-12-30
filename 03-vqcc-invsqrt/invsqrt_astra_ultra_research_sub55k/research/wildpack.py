# SPDX-License-Identifier: Apache-2.0
"""Compress the reachable scale and mantissa support by reversible linear
changes and measured Boolean eliminations. Six variables, at most 15 states."""
from common import *
from itertools import combinations
def span(cols):
    A=[0]
    for f in cols:A += [x^f for x in A]
    return A
def vec(pts,n):
    return [sum(((p>>j)&1)<<i for i,p in enumerate(pts))for j in range(n)]
def axes(n,mask):
    p=(mask&-mask).bit_length()-1
    return p,[(1<<j)^((1<<p)if mask>>j&1 else 0)for j in range(n)if j!=p]
def minimal(x,one):
    # For any nonzero projection kernel all remaining parities can be
    # chosen arbitrarily. Try a basis leaving the removed signal quadratic.
    n=len(x);T=span(x)
    for mask in range(1,1<<n):
        p,M=axes(n,mask);B=[T[i] for i in M];w=span(B)
        D={v:(i,0) for i,v in enumerate(w)};D.update({v^one:(i,1) for i,v in enumerate(w)})
        if len(set(sum(((b>>i)&1)<<j for j,b in enumerate(B))for i in range(one.bit_length())))<one.bit_length():continue
        for a,b in combinations(range(1,1<<(n-1)),2):
            if a^b<b:continue
            u=D.get(x[p]^(w[a]&w[b]))
            if u!=None:
                yield B,dict(direction=mask,drop=p,basis=M,a=a,b=b,linear=u[0],const=u[1])
                break
def first(x,one):
    n=len(x);T=span(x)
    for mask in range(1,1<<n):
        p,M=axes(n,mask);B=[T[i]for i in M];w=span(B)
        for a,b in combinations(range(1,1<<(n-1)),2):
            if a^b<b:continue
            v=w[a]&w[b]
            if v in T or v^one in T:continue
            yield B+[x[p]^v],dict(direction=mask,drop=p,basis=M,a=a,b=b,linear=0,const=0)
def direct(x,one):
    count=0
    for B,s in minimal(x,one):
        count+=1
        for C,t in minimal(B,one):
            return [s,t],C,count
    return None,None,count
def run():
    data=json.loads((BASE/'receipts/wildref.json').read_text())['zero_tail']
    result={}
    for name in ('raw','actual'):
        a=data[name];X=vec(a,6);one=(1<<len(a))-1
        trial=0
        steps,C,k=direct(X,one)
        print(name,'projectable',k,'direct',steps,flush=True)
        if not steps:
            for y,v in first(X,one):
                trial+=1
                steps,C,_=direct(y,one)
                if steps:
                    steps=[v]+steps;break
        print(name,'trials',trial,'result',steps,flush=True)
        if not steps:continue
        labels=[sum(((b>>i)&1)<<j for j,b in enumerate(C)) for i in range(len(a))]
        assert len(set(labels))==len(a)
        result[name]=dict(states=a,labels=labels,steps=steps,projectable=k,trial=trial)
    write('wildpack',dict(cases=result))
if __name__=='__main__':run()
