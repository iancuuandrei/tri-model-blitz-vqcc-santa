# SPDX-License-Identifier: Apache-2.0
"""Choose a hybrid low Cuccaro chain and clean upper checkpoint schedule."""
from core import NW,ONE

def split(src,tgt,cin,C):
    n=len(tgt)
    alias=int(cin is None and src[0]==ONE)
    if not alias and not isinstance(cin,int):return
    first=alias
    used={cin}
    L=max(0,n-2-alias)
    full=NW.plan(L,C)[1]
    if full==float('inf'):
        full=2*L-C+2 if NW.cuccaro_need(src,tgt,cin)<=C else float('inf')
    choices=[]
    for i in range(first,n-2):
        a=src[i]
        if a in used or not isinstance(a,int):break
        used.add(a)
        k=i+1
        val=2*(k-first)+NW.plan(n-k-2,C)[1]
        if val<full:choices.append((val,k))
    return min(choices)[1] if choices else None

def partial(c,src,tgt,cin,debts,C,k):
    first=int(cin is None and src[0]==ONE)
    z=tgt[0] if first else cin
    chain=[]
    for i in range(first,k):
        x,y=src[i],tgt[i]
        c.cx(x,y)
        c.cx(x,z)
        c.ccx(z,y,x)
        if i+1 in debts:c.z(x,debts[i+1])
        chain.append((x,y,z))
        z=x
    sub={i-k:m for i,m in debts.items() if i>k}
    NW.game_add(c,src[k:],tgt[k:],z,sub,C)
    for x,y,z in reversed(chain):
        c.ccx(z,y,x)
        c.cx(x,z)
        c.cx(z,y)
    if first:c.x(tgt[0])

def basis(T,masks):
    # Express all independent parities on different wires. A Cuccaro
    # chain can borrow them because no later source needs the same pivot.
    n=len(T)
    avail=set(range(n));seq=[];signals=[]
    v=list(masks)
    for j,k in enumerate(v):
        if not k&((1<<n)-1):
            signals.append(ONE if k else None)
            continue
        p=next((x for x in sorted(avail) if k>>x&1),None)
        if p is None:return
        avail.remove(p)
        w=T[p]
        for x in range(n):
            if x!=p and k>>x&1:seq.append(('CX',T[x],w,None))
        if k>>n:seq.append(('X',w,None))
        for i in range(j+1,len(v)):
            if v[i]>>p&1:v[i]^=k^(1<<p)
        signals.append(w)
    return seq,signals
