# SPDX-License-Identifier: Apache-2.0
"""High bank functions on triples, using only address algebra.
On each triple t=00,01,10 the function (t0 + u)(t1 + v) + w is universal.
The final quadrant is repartitioned into smaller triples using the upper bits
of the six-bit inner address. This handles domains beyond the 192-bit solver.
"""
from wave import pattern
from bank import *
def table(H,J,terms,twist,extras=None):
    assert 180<=H<=240
    full=(1<<H)-1
    x=[sum(((i>>j)&1)<<i for i in range(H)) for j in range(8)]
    base={128:full,**dict(enumerate(x,3))}
    if extras:base.update(extras)
    q=base.copy();events=[];tower=[]
    first=11+J*7
    spanq=lookup(q)
    def slot():
        return next(i for i in range(first,128) if i not in q)
    def grow(a,b):
        if solve(spanq,a&b) is not None:return
        i=slot()
        left,right=solve(spanq,a),solve(spanq,b)
        assert left and right
        events.append(('A',i,left,right,a&b));q[i]=a&b;tower.append(i)
        assert add(spanq,a&b,1<<i) is None
    def mon(m):
        return sum((i&m==m)<<i for i in range(H))
    tail=H-192
    if tail<=0:g=0
    elif tail<=12:g=2
    elif tail<=24:g=3
    else:g=4
    if not g:
        for i in range(1,64):
            j=i&-i
            if j!=i:grow(mon(j),mon(i^j))
        groups=[(i,i+64,i+128) for i in range(64)]
        t0,t1=x[6:]
    else:
        grow(x[6],x[7])
        top=x[6]&x[7]
        clean=top^full
        for i in range(1,1<<g):
            j=i&-i
            if j!=i:grow(mon(j),mon(i^j))
        for i in range(1,64):
            j=i&-i
            grow(mon(i^j)&clean,mon(j))
        groups=[(i,i+64,i+128) for i in range(64)]
        groups.extend([(192+i,192+i+(1<<g),192+i+(2<<g)) for i in range(1<<g)])
        t0=(x[6]&clean)^(x[g]&top)
        t1=(x[7]&clean)^(x[g+1]&top)
    masks=[sum(1<<j for j in row if j<H) for row in groups]
    assert sum(masks)==full and all(solve(spanq,m)!=None for m in masks)
    assert solve(spanq,t0)!=None and solve(spanq,t1)!=None and not t0&t1
    def rebase():
        if not twist:return
        for ctrl in bits(solve(spanq,pattern(H))):
            for dest in bits(twist):events.append(('X',dest) if ctrl==128 else ('C',ctrl,dest))
    rebase()
    free=[i for i in range(first,128) if i not in q]
    if len(free)<7:raise ValueError(('insufficient triple slots',H,J,len(q),len(free)))
    events.append(('L',free[:4]))
    def need(z,i):
        if (m:=solve(spanq,z))!=None:return m
        u,v=t0,t1
        for (a,b,c),mask in zip(groups,masks):
            if (z>>a^z>>c)&1:u^=mask
            if (z>>a^z>>b)&1:v^=mask
        l,r=solve(spanq,u),solve(spanq,v)
        w=solve(spanq,z^(u&v))
        assert l and r and w is not None
        events.append(('A',i,l,r,u&v))
        q[i]=u&v
        return w^(1<<i)
    for y,z,h,g,fan in terms:
        a,b=need(h,free[4]),need(g,free[5])
        events.append(('P',y,z,a,b,fan,free[6]))
        for i in free[4:6]:
            if i in q:events.append(measure(q,i,H))
    # Complete any missing pure high directions. Their fan-out is
    # solved globally by the writer, including the mixed AND residues.
    cover=span(list(base.values())+[ev[4] for ev in events if ev[0]=='A'])
    for j in range(H):
        if add(cover,1<<j,0) is None:
            need(1<<j,free[4]);events.append(measure(q,free[4],H))
    events.append(('D',))
    rebase()
    for t in reversed(tower):events.append(measure(q,t,H))
    assert q==base
    return base,events,dict(H=H,cap=len(spanq),initial=len(tower),high=sum(v[0]=='A' for v in events),triples=len(groups))

