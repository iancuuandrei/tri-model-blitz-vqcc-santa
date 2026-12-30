# SPDX-License-Identifier: Apache-2.0
"""Search linear coordinate choices of the prefix sign's nonlinear temporaries.
Three physical positions are available, including the output. The live nonlinear
part is a subspace, and a one-bit overwrite keeps a codimension-one subspace."""
from common import *
from time_span import Lin,pack
from collections import defaultdict,deque,Counter
from functools import lru_cache as memo
from itertools import combinations
def transform(V):
    out=[0]
    for v in V:out.extend([w^v for w in out])
    return out
def members(V):
    while V:
        m=V&-V; yield m.bit_length()-1; V^=m
def add(V,v):
    if (V>>v)&1:return V
    return V|sum(1<<(w^v) for w in members(V))
def basis(V):
    result=[];s=1
    for v in members(V):
        if not (s>>v)&1:
            result.append(v);s=add(s,v)
            if s==V:break
    return result
def drop(V):
    b=basis(V)
    # Keep one representative for each nonzero linear functional.
    for mask in range(1,1<<len(b)):
        k=(mask&-mask).bit_length()-1;w=1
        for i,m in enumerate(b):
            if k!=i:w=add(w,m^(b[k] if mask>>i&1 else 0))
        yield w,b[k]
def high22():
    from words import get,chunks
    key=set()
    w=get()
    for x in chunks(65536):
        y=w['Y'][x-1].astype(I)
        v=(w['q'][x-1].astype(I)&127)>>1
        key.update(map(int,np.unique(v|(((y>>20)&3)<<6))))
    idx=np.array(sorted(key),I)
    assert len(set(idx&127))==len(idx)
    X=[pack(idx>>j&1) for j in (5,4,3,2,1,0,6)]
    inputs=[([0,1,2,4,5,6],[3,5,6]),([0,1],[2,4,7]),([0,3,7,8],[5,6,7,8]),
            ([1,3],[2,4]),([1,3,4,5,7,8],[2,7,8]),([0,4,5,7,9],[2,5,6,7,8])]
    pairs=[tuple(sum(1<<j for j in s) for s in g) for g in inputs]
    out=sum(1<<j for j in [0,1,4,5,8,10,11,12])
    return X,pairs,out,pack(idx>>7&1),len(idx)
class Solver:
    def __init__(self,x,g,mask,expected,count):
        self.one=(1<<count)-1;self.h=len(x)
        self.x=x;self.G=g;self.M=mask;self.goal=mask>>self.h
        h=[]
        for a,b in g:
            t=transform(x+h);h.append(t[a]&t[b])
        self.t=transform(h);self.all=transform(x)
        assert self.all[mask%len(self.all)]^self.t[self.goal]==expected
        self.n=len(g)
        self.full=Lin(count)
        for t in [self.one]+x+h:assert self.full.add(t) is None
        self.scale=len(self.all);self.fmask=self.scale-1
    @memo(None)
    def free(self,w):
        arr=self.x+[self.t[m] for m in basis(w)]
        q=Lin(0)
        q.add(self.one)
        for i,v in enumerate(arr):
            q.add(v)
            for u in arr[:i]:q.add(u&v)
        return sum(1<<j for j,v in enumerate(self.t) if q.add(v,solve=True)==0)
    @memo(None)
    def products(self,w,extended):
        found={}
        for i,(l,r) in enumerate(self.G):
            if ((w>>(l>>self.h))&1) and ((w>>(r>>self.h))&1):
                found[1<<i]=(l,r,0)
        if extended:
            sites=basis(w)
            X=self.x+[self.t[m] for m in sites]
            n=len(X)
            Y=transform(X);expand=transform([1<<j for j in range(self.h)]+[p<<self.h for p in sites])
            T=Lin(0,True)
            for i,v in enumerate([self.one]+self.x+[self.t[1<<i] for i in range(self.n)]):
                assert T.add(v,i) is None
            # Intersect the free quadratic span with the desired product space.
            # Only search when some class remains unknown.
            reachable=set(members(self.free(w)))
            if len(reachable)>w.bit_count()*(1+len(found)):
                for a in range(1,len(Y)):
                    for b in range(a+1,len(Y)):
                        if a^b<=b:continue
                        k=T.add(Y[a]&Y[b],solve=True)
                        if k is None:continue
                        assert not k&1
                        q,p=divmod(k>>1,self.scale)
                        if q and not w>>q&1 and q not in found:
                            found[q]=(expand[a],expand[b],p)
        return found
    def search(self,C=3,limit=6,ext=False):
        Q=deque([1]);cost={1:0};parent={};goal=1|(1<<self.goal)
        while Q:
            v=Q.popleft();d=cost[v]
            if v==goal:
                a=[]
                while v!=1:
                    p,e=parent[v];a.append((basis(p),e,basis(v)));v=p
                return dict(cost=d,steps=a[::-1],states=len(cost))
            def step(t,tag,s):
                if t==v or d+s>limit or cost.get(t,999)<=d+s:return
                cost[t]=d+s;parent[t]=(v,tag)
                if s:Q.append(t)
                else:Q.appendleft(t)
            for w,y in list(drop(v))+([(v,0)] if v.bit_count()<1<<C else []):
                if y and self.free(w)>>y&1:step(w,('erase',y),0)
                if d>=limit:continue
                for g,s in self.products(w,ext).items():
                    if not(w>>(g^y)&1):step(add(w,g^y),('and',y,g,s),1)
        return dict(cost=None,states=len(cost),counts=sorted(Counter(cost.values()).items()))
if __name__=='__main__':
    data=high22();s=Solver(*data)
    for ext in (False,True):
        for c in (3,4):
            q=s.search(C=c,ext=ext);print(c,ext,q,flush=True)
    print(s.products.cache_info())
