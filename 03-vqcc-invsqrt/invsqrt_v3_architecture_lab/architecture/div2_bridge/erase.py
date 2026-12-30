# SPDX-License-Identifier: Apache-2.0
"""Erase a classical table value by X measurement and a bilinear phase.
For the small bank of dirty low monomials use a before/after echo:
 CZ(g,d) CZ(g,d xor product) only depends on the product.
The high address is walked once per bank using unary iteration.
"""
import numpy as np
from qrom import product,dirty

def high_scan(c,hi,visit):
    assert len(hi)>=2 and len(c.free)>=len(hi)-1
    def branch(i,h,g):
        if i<0:
            visit(h,g);return
        x=hi[i];w=c.and_compute(g,x)
        branch(i-1,h+(1<<i),w)
        c.cx(g,w)
        branch(i-1,h,w)
        c.cx(g,w)
        c.and_erase(g,x,w)
    x=hi[-1]
    branch(len(hi)-2,1<<(len(hi)-1),x);c.x(x)
    branch(len(hi)-2,0,x);c.x(x)

def erase(c,addr,data,table):
    """The data are zero on return but still reserved by the caller."""
    n=len(addr)
    bits=[c.hmr(w) for w in data]
    c.free_(data)
    # Use up to six high bits. A five-clean guard stack serves 64 high addresses.
    h=min(len(c.free)+1,6,(n+1)//2)
    assert h>=3
    k=n-h;lo=addr[:k];hi=addr[k:]
    values=np.array(table,dtype=np.int64).reshape(1<<h,1<<k).copy()
    for i in range(k):
        a=values.reshape(-1,2,1<<i)
        a[:,1]^=a[:,0]
    avail=sorted(set(range(c.cap))-set(addr)-set(c.free))
    masks=[i for i in range(1,1<<k) if i.bit_count()>1 and (values[:,i]&((1<<len(bits))-1)).any()]
    def pay(g,a,word):
        for j,bit in enumerate(bits):
            if word>>j&1:
                if a is None:c.z(g,bit)
                else:c.cz(g,a,bit)
    for start in range(0,max(1,len(masks)),len(avail)):
        chunk=masks[start:start+len(avail)]
        wires=avail[:len(chunk)]
        def visit(ix,g):
            for m,y in zip(chunk,wires):pay(g,y,int(values[ix,m]))
        def both(ix,g):
            visit(ix,g)
            if start==0:
                pay(g,None,int(values[ix,0]))
                for i,x in enumerate(lo):pay(g,x,int(values[ix,1<<i]))
        if chunk:high_scan(c,hi,visit)
        at=len(c.ops)
        for mask,y in zip(chunk,wires):
            cs=[x for i,x in enumerate(lo) if mask>>i&1]
            product(c,cs,y,dirty(c,cs+[y],max(0,len(cs)-2)))
        sub=c.mirror(c.ops[at:]);high_scan(c,hi,both);c.ops.extend(sub)
    c.reclaim(data)

def lookup_clean(c,addr,data,tab,load):
    at=len(c.ops);load(c,addr,data,tab)
    def undo():erase(c,addr,data,tab)
    c.install(at,undo)

