# SPDX-License-Identifier: Apache-2.0
"""A measured prefix can be a quadratic form plus one cubically controlled
adjacent pair. Search all orders without changing the existing records."""
from normcut import *
from functools import lru_cache as memo
from collections import Counter
import heapq
def compress():
    x,X,V=data(3);names=list(V)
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
    C=[[red((u&v)&z)for z in [T[20]^T[21]]+W] for u,v in zip(T[::2],T[1::2])]
    print('dimension',len(A.b)-h,flush=True)
    return x,X,names,W,J,U,R,C
def path():
    x,X,names,W,J,U,R,C=compress();n=len(names)
    @memo(None)
    def ready(m):
        L=Lin(0)
        sel=[i for i in range(n)if m>>i&1]
        for i in sel:
            L.add(J[i])
            for v in U[i]:L.add(v)
            for j in sel:
                if i==j:break
                L.add(R[i][j])
        def red(z):
            ans=0
            while z:
                p=z.bit_length();t=L.b.get(p)
                if t is None:ans^=1<<(p-1);z^=1<<(p-1)
                else:z^=t
            return ans
        B=[None]*n
        need=[]
        for i in range(n):
            if m>>i&1:continue
            v=red(J[i])
            if v:need.append((i,v))
            else:B[i]=[0]
        if need:
            for j,block in enumerate(C):
                row=[red(block[0])]+[red(block[i+1])for i in sel]
                if not any(row):continue
                for i,v in need:
                    if B[i] is not None:continue
                    p=solve(row,v)
                    if p is not None:
                        B[i]=[1,j,[s for k,s in enumerate(['P1']+[names[u]for u in sel])if p>>k&1]]
        return B
    root=(1<<n)-1;prev={root:(0,[])};todo=[(0,root)];process=0
    best=99;proof=None;stats={}
    while todo:
        d,m=heapq.heappop(todo)
        if d>5 or d>=best:break
        dr,o=prev[m]
        if d!=dr:continue
        process+=1
        if not m:best=d;proof=o;break
        for i in range(n):
            if not (m>>i&1):continue
            z=m^(1<<i)
            if z in prev and prev[z][0]<=d:continue
            side=ready(z)[i]
            if side is None:continue
            n0=d+side[0]
            if z in prev and prev[z][0]<=n0:continue
            w=o+[[names[i],side]]
            prev[z]=n0,w;heapq.heappush(todo,(n0,z))
            if not z:best=n0;proof=w;break
        if process%750==0:print(process,d,len(prev),best,ready.cache_info(),peak(),flush=True)
    terminal=[(d,m.bit_count(),[names[j]for j in range(n)if m>>j&1],o) for m,(d,o)in prev.items()]
    top=sorted(terminal,key=lambda t:(t[1],t[0]))[:10]
    print('claimed',best,proof,'states',process,'top',[(t[0],t[2])for t in top],flush=True)
    write('clean65',dict(proof=proof,best=best,visited=process,witness_count=len(x),top=top))
if __name__=='__main__':path()
