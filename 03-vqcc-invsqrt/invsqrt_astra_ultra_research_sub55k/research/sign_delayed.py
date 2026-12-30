# SPDX-License-Identifier: Apache-2.0
"""Backward search allowing a phase to be discharged cumulatively at later points."""
from sign_schedule import *
def subranges(V):
    yield V
    if V==1:return
    seen={V};todo=[V]
    for v in todo:
        for u,y in drop(v):
            if u not in seen:seen.add(u);todo.append(u);yield u
def visit(s,C):
    W=1|(1<<s.goal);U=(1<<s.n)-1
    steps=[];stats=Counter();seen=defaultdict(list)
    @memo(None)
    def cols(V):
        cols0=[]
        used=[]
        for i in basis(V):
            a=s.t[i]
            cols0.append(a)
            for x in s.x+used:cols0.append(x&a)
            used.append(a)
        return cols0
    @memo(None)
    def sup(mask):
        return [v for v in range(1,1<<s.n) if not v&~mask]
    def sol(v,L):
        while v:
            k=v.bit_length();q=L.get(k)
            if q is None:return False
            v^=q
        return True
    def addcol(y,L):
        while y:
            k=y.bit_length();q=L.get(k)
            if q is None:L[k]=y;break
            y^=q
    B={}
    for j,x in enumerate([s.one]+s.x):
        addcol(x,B)
        for t in s.x[:j-1] if j else []:addcol(x&t,B)
    def search(V,G,L):
        stats['calls']+=1
        if G==0:return V==1
        M=L.copy()
        for v in cols(V):addcol(v,M)
        for t in seen[V,G]:
            if len(t)>=len(M) and all(sol(y,t) for y in M.values()):return False
        seen[V,G].append(M);stats['states']+=1
        # The next product in the reverse direction can have no surviving
        # later read. Its two physical controls must survive the overwrite.
        union=0
        for v in basis(V):union|=v
        for j in reversed(range(s.n)):
            A=1<<j
            if not (union&A):continue
            if any(G>>i&1 and ((p|q)>>s.h)&A for i,(p,q) in enumerate(s.G)):continue
            p,q=s.G[j]
            X=0;y=0
            for w in members(V):
                if w&A:y=w
                else:X|=1<<w
            if not X>>(p>>s.h)&1 or not X>>(q>>s.h)&1:continue
            pre=add(X,y^A)
            steps.append((basis(pre),'and',j,y^A,basis(V)))
            if search(pre,G^A,M):return True
            steps.pop()
        if V.bit_count()<1<<C:
            for u in sup(G):
                if V>>u&1 or not sol(s.t[u],M):continue
                if any(u^v<u for v in members(V)):continue
                new=add(V,u)
                steps.append((basis(new),'measure',u,basis(V)))
                if search(new,G,M):return True
                steps.pop()
        return False
    ok=search(W,U,B)
    return dict(found=ok,steps=steps[::-1],capacity=C,stats=dict(stats))
if __name__=='__main__':
    s=Solver(*high22())
    a=visit(s,3);print(a,flush=True)
    b=visit(s,4);print(b,flush=True)
    write('sign_delayed',dict(w22=[a,b]))
