# SPDX-License-Identifier: Apache-2.0
"""A broader exact finite-horizon game for HMR on an independent carry chain.
V is a linear subspace of retained carry parities, encoded as a bitset of members.
h is the known sign obligation reduced modulo all currently free debt directions.
"""
from common import *
from functools import lru_cache as memo
def members(S):
    while S:
        b=S&-S;yield b.bit_length()-1;S^=b
def add(V,v):
    if (V>>v)&1:return V
    return V|sum(1<<(w^v) for w in members(V))
def basis(V):
    s=1
    for v in members(V):
        if not (s>>v)&1:
            yield v;s=add(s,v)
            if s==V:break
def game(N,C,budget,linear=True,adaptive=True):
    # State count grows rapidly. Keep the 7-carry, 3-wire analysis bounded.
    inf=100000.;policy={}
    @memo(None)
    def data(j,V):
        b=tuple(basis(V))
        # Free space includes live parities and one-step carry phases on live anchors.
        free=V;places=[];cubic=set()
        for i in range(j+1):
            if i and not (V>>(1<<(i-1)))&1:continue
            if i<j:
                free=add(free,1<<i)
                if len(b)<C and not (V>>(1<<i))&1:places.append((i+1,add(V,1<<i)))
            if i+1<j:cubic.add(1<<(i+1))
        m=tuple(members(free))
        rep=bytes(min(t^u for u in m) for t in range(1<<j))
        return free,rep,places,tuple(sorted({rep[u] for u in cubic if rep[u]}))
    @memo(None)
    def sub(V):
        b=tuple(basis(V))
        forw=[]
        for i,t in enumerate(b):
            for mask in range((1<<i) if linear else 1):
                w=1
                for m,r in enumerate(b):
                    if m!=i:w=add(w,r^(t if mask>>m&1 else 0))
                forw.append((w,t))
        return forw
    @memo(None)
    def shrink(j,V):
        free=data(j,V)[0];out=[]
        for W,t in sub(V):
            rep=data(j,W)[1]
            # Once the measurement outcome is known it can be paired with
            # any retained component at no cost.
            lost=rep[t]
            choices=set(rep[z] for z in members(free)) if adaptive else {0}
            choices=tuple(sorted(c for c in choices if c<=c^lost))
            out.append((W,t,lost,choices))
        return out
    def fn(j,V,h,b,done):
        return best(j,V,data(j,V)[1][h],b,done)
    @memo(None)
    def best(j,V,h,b,done):
        if done and V==1 and not h:return 0.
        if len(policy)>370000:raise MemoryError(('policy',len(policy)))
        has=not j or (V>>(1<<(j-1)))&1
        val=inf;action=None
        if not done and has:
            if j==N:
                # The last data gate consumes no new workspace.
                return fn(j,V,h,b,True)
            if V.bit_count()<(1<<C):
                val=fn(j+1,add(V,1<<j),h,b,False)
                action=('advance',j+1)
                if not val:return 0.
        for W,t,lost,choices in shrink(j,V):
            for c in choices:
                x=fn(j,W,h^c,b,done)
                if x>=val*2:continue
                y=fn(j,W,h^c^t,b,done) if lost else x
                z=(x+y)/2
                if z<val:
                    val=z;action=('drop',W,t,c)
                    if not val:return 0.
        if b>0 and val>1:
            free,rep,places,cubic=data(j,V)
            if h:
                for t in cubic:
                    z=1+fn(j,V,h^t,b-1,done)
                    if z<val:val=z;action=('pay',t)
            if val>1:
                for t,W in places:
                    z=1+fn(j,W,h,b-1,done)
                    if z<val:val=z;action=('place',t)
        if val<inf:policy[(j,V,h,b,done)]=action
        return val
    t=time.perf_counter()
    a=fn(0,1,0,budget,False)
    print(N,C,budget,linear,adaptive,'answer',a+N+1,'states',best.cache_info().currsize,'pol',len(policy),round(time.perf_counter()-t,3),'peak',peak(),flush=True)
    result=dict(L=N,C=C,budget=budget,linear=linear,adaptive=adaptive,answer=a+N+1,states=best.cache_info().currsize,space_states=data.cache_info().currsize)
    best.cache_clear();policy.clear();data.cache_clear();sub.cache_clear();shrink.cache_clear()
    return result
if __name__=='__main__':
    L,C,B=map(int,sys.argv[1:4])
    a=[game(L,C,B,l,k) for l,k in [(False,False),(False,True),(True,True)]]
    write(f'pebble_{L}_{C}_{B}',dict(rows=a))
