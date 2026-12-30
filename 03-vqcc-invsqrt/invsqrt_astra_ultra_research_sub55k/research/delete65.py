# SPDX-License-Identifier: Apache-2.0
"""Elimination order search on inverse normalization labels."""
from normcut import *
from functools import lru_cache as memo
from collections import Counter
def components(n=2):
    x,X,V=data(n);names=list(V)
    T=list(X.values())
    A=Lin(len(x),True);A.add((1<<len(x))-1,'constant')
    for j,u in enumerate(T):
        A.add(u,('x',j))
        for t in range(j):A.add(u&T[t],('q',j,t))
    h=len(A.b)
    def red(z):
        a=A.add(z,0);return ((1<<(len(A.b)-1))if a is None else a)>>h
    W=list(V.values());J=[red(w)for w in W]
    U=[[red(v&u)for u in T]for v in W]
    R=[[red(v&u)for u in W]for v in W]
    return x,X,names,W,J,U,R
def order():
    x,X,names,W,J,U,R=components();n=len(names)
    A=[1<<i for i in range(n)]
    def listmask(a):return [names[i]for i in range(n)if a>>i&1]
    @memo(None)
    def ready(m):
        L=Lin(0)
        for i in range(n):
            if m>>i&1:
                L.add(J[i])
                for v in U[i]:L.add(v)
                for j in range(i):
                    if m>>j&1:L.add(R[i][j])
        return sum(1<<j for j in range(n)if m>>j&1 or L.add(J[j],solve=True)is not None)
    root=(1<<n)-1;seen={root:[]}
    todo=[root];final=[]
    for mask in todo:
        ok=False
        for i in range(n):
            if mask>>i&1:
                v=mask^(1<<i)
                if (ready(v)>>i)&1:
                    ok=True
                    if v not in seen:seen[v]=seen[mask]+[names[i]];todo.append(v)
        if not ok:final.append(mask)
    final.sort(key=int.bit_count)
    print('reachable',len(seen),'final',len(final),'hist',Counter(w.bit_count()for w in final))
    cases=[dict(live=listmask(m),order=seen[m]) for m in final]
    for c in cases[:14]:print(c['live'],'undo',c['order'])
    write('delete65',dict(witnesses=len(x),reach=len(seen),final=cases,keys=names))
if __name__=='__main__':order()
