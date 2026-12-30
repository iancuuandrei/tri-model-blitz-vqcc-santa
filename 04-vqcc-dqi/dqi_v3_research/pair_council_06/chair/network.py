# SPDX-License-Identifier: Apache-2.0
"""Compiled direct permutation from the unrotated output of astra_split to R5 h=1.
Public offline two-coloring, 36 quantum control cases, bounded native ancilla schedule.
"""
from pathlib import Path
from functools import lru_cache
import sys
HOME=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HOME/'astra_route'))
from gates import Circuit
import route

def perm(n):
    # Raw [reverse(V),U ; reverse(R-), L-]. Final [U,L-,V,R-].
    return [*range(n,35),*range(n+35,70),*range(n-1,-1,-1),*range(n+34,34,-1)]

def plan(wires,p,flip=False):
    # p[k] is the input local index wanted on output k.
    m=len(p)
    if m<=1:return []
    assert sorted(p)==list(range(m))
    if m==2:return [(wires[0],wires[1],p[0])]
    edges=[[] for _ in p]
    for i in range(0,m-1,2):
        for a,b in [(i,i+1),(p[i],p[i+1])]:
            edges[a].append(b);edges[b].append(a)
    color=[-1]*m
    def paint(i,c):
        if color[i]!=-1:
            assert color[i]==c
            return
        color[i]=c
        for j in edges[i]:paint(j,1-c)
    # Force the last input pair straight when m is even. For odd widths the unmatched
    # input and output are the endpoints of an alternating path of even length.
    paint(m-1,(m-1)%2)
    if m%2:assert color[p[-1]]==0
    for i in range(m):
        if color[i]==-1:paint(i,(i%2)^int(flip))
    front=[(wires[i],wires[i+1],color[i]) for i in range(0,m-2,2)]
    end=[(wires[i],wires[i+1],color[p[i]]) for i in range(0,m-1,2)]
    middle=[]
    for c in (0,1):
        ids=wires[c::2]
        order=[x//2 for x in p if color[x]==c]
        middle.extend(plan(ids,order,flip))
    return front+middle+end

def schedule(flip):
    dist=[plan(list(range(70)),perm(k),flip) for k in range(36)]
    result=[]
    for gates in zip(*dist,strict=True):
        a,b=gates[0][:2];assert all(z[:2]==(a,b) for z in gates)
        val=[z[-1] for z in gates]
        # Restricted Möbius transform. {0,...,35} is closed under submasks.
        for j in range(6):
            for i in range(36):
                if i>>j&1:val[i]^=val[i^(1<<j)]
        result.append((a,b,tuple(j for j,x in enumerate(val) if x)))
    for n in range(36):
        f=list(range(70))
        for a,b,sub in result:
            if sum((n&v)==v for v in sub)&1:f[a],f[b]=f[b],f[a]
        assert f==perm(n)
    return result
@lru_cache(None)
def switches():
    return min((schedule(False),schedule(True)),key=lambda t:sum(any(z) for i,j,z in t))

def transpose(c,back):
    # q[0] denotes a constant, isolated via X on a nonconstant pivot.
    q={0:None};gates=[]
    for i,b in enumerate(route.M):q[1<<i]=b
    for m in range(1,36):
        if m in q:continue
        one=m&-m
        t=846+len(gates)
        q[m]=t
        gates.append((q[one],q[m^one],t))
    assert len(gates)==29 and max(q[k] for k in range(1,36))==874
    for x,y,z in gates:c.ccx(x,y,z)
    for i,j,sub in switches()[::(-1 if back else 1)]:
        if not sub:continue
        if sub==(0,):
            for k in range(12):c.swap(12*i+k,12*j+k)
        else:
            def use(t):
                for k in range(12):c.cswap(t,12*i+k,12*j+k)
            c.combine([q[t] for t in sub],use)
    for x,y,z in reversed(gates):c.pay_and(z,x,y)
    c.stage("one_direct_network")

def complement(c):
    # Replace n by 35-n in place. Low two bits flip, high four bits become 8-(n>>2).
    a,b,x,y,z,t=route.M;p=846
    c.x(a);c.x(b);c.x(t)
    c.cx(x,p);c.cx(y,p);c.ccx(x,y,p)
    c.cx(p,t);c.cx(z,t);c.ccx(p,z,t)
    c.cx(p,z)
    c.pay_and(p,x,y,True)
    c.cx(x,y)
    c.stage('complement_degree')

def bridge(back=False):
    c=Circuit(846 if not back else 851)
    if back:
        route.order(c,True);route.header(c,True);route.stagger(c,True)
        complement(c);transpose(c,True)
    else:
        transpose(c,False);complement(c)
        route.stagger(c,False);route.header(c,False);route.order(c,False)
    return c
def proof():
    c=Circuit(846);transpose(c,False);complement(c)
    # Each lane represents one independent bit of a full payload, at a fixed degree.
    width=841;M=(1<<width)-1
    patterns=[sum(1<<(width*i+j) for i in range(36)) for j in range(840)]
    degree=lambda val:[sum(M<<(width*n) for n in range(36) if val(n)>>j&1) for j in range(6)]
    z=c.run(patterns+degree(lambda x:x),width*36)
    assert z[840:846]==degree(lambda x:35-x) and not any(z[846:])
    for n in range(36):
        for i,j in enumerate(perm(n)):
            for k in range(12):assert (z[12*i+k]>>(width*n))&M==1<<(12*j+k)
    return c.stats()
if __name__=="__main__":
    print("VERIFIED",len(switches()),sum(any(t) for i,j,t in switches()),proof())
    print(bridge().stats(),bridge(True).stats())
