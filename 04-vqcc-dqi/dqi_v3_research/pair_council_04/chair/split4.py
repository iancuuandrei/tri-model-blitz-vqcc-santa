# SPDX-License-Identifier: Apache-2.0
"""Only a clean two-word XOR selector is unpriced. Both quotient and merge run as physical circuits."""
import sys
import numpy as np
from three_factor import OLD
sys.path.insert(0,str(OLD/"chair"))
from locator import pack,unpack,call
from complement import Circuit
from tree import maps

def frontier(active,marker,i,n):
    # CPU-only lower scan bound from the actual previous slot. Dropping this optimization
    # and starting at one on every call gives the same function on its promise.
    if not i:return np.zeros(n,dtype=np.uint16)
    last=active[2*(35-i)]
    if not marker:return unpack([last],n).ravel()
    assert len(last)==8 and len(marker)==15+i
    hi=[0]*4
    seen=0
    for j in reversed(range(16)):
        tail=marker[i-1+j]&~seen;seen|=tail
        for bit in range(4):
            if j>>bit&1:hi[bit]^=tail
    assert seen==(1<<n)-1
    return unpack([last+hi],n).ravel()

def stencil(t,s,p,c,j,back):
    m=len(c)
    # x_j ^= s*x_(j+1) + p*x_(j+2), x_(j+1) ^= s*x_(j+2) + p*x_(j+3).
    # The last coefficient is the constant one. First add the only term that reads
    # x_(j+1), then allow the other two products to overwrite it. Reverse for division.
    L,R,U=c[j:j+3]
    V=c[j+3] if j+3<m else None
    def h():
        t.add(U,R);t.product(s,0,R,0,target=L);t.add(U,R)
    def common():
        t.add(s,p);t.add(L,R)
        t.product(p,0,U,0,target=L)
        t.add(L,R);t.add(s,p)
    def k():
        if V is None:
            t.product(p,0,U,0,target=R);t.add(p,R)
        else:
            t.add(U,V);t.product(p,0,V,0,target=R);t.add(U,V)
    if back:h();common();k()
    else:k();common();h()

def split(data,n,r,back,lo,lib,live):
    m=r-2
    assert m>=3 and m%2 and len(data)==r
    pad=[[0]*12 for i in range(70-r)]
    t=Circuit(data+pad,n,max_spare=24,hash_events=False)
    A,B=t.words[:2];c=t.words[2:r]
    t.words=t.words[:r]
    Z,Y=t.alloc(12),t.alloc(12)
    def oracle():
        value=unpack([[t.v[b] for b in w] for w in t.words],n)
        target=unpack([[t.v[b] for b in w] for w in (Z,Y)],n)
        call(lib.choice_xor,n,r,value,lo,target)
        for word,new in zip((Z,Y),pack(target)):
            for idx,v in zip(word,new):t.v[idx]=v
    if back:
        s,p=A,B
        t.product(p,0,c[0],0,target=Z)
        t.product(s,0,c[0],0,target=Y)
        t.product(p,0,c[1],0,target=Y)
        t.stage("materialize two coefficients")
    else:
        oracle()
        s,p=Z,Y
    if not back:t.add(s,c[-1])
    indices=range(0,m-1,2)
    for j in (indices if back else reversed(indices)):stencil(t,s,p,c,j,back)
    if back:t.add(s,c[-1])
    t.stage("in-place adjacent coefficients")
    t.swap(A,Z);t.swap(B,Y)
    if not back:
        # The old D0,D1 can now be measured against live s,p,C0,C1.
        t.product(B,0,c[0],0,erase=Z)
        for k,b in enumerate(Y):
            t.measure(b)
            for x,y in maps(0)[1][k]:
                t.pay(A[x],c[0][y]);t.pay(B[x],c[1][y])
            t.finish_measure()
        t.stage("low coefficient phase payment")
    else:
        oracle()
        t.release_word(Z);t.release_word(Y)
        t.stage("final wire relabel")
    out=t.export_planes()
    bill=t.summary()
    assert not any(t.v[12*r:840])
    assert bill['Q']==864 and bill['T']==42*(3*((m-1)//2)+3*int(back))
    assert bill['ops'].get('HMR',0)==(0 if back else 24)
    bill['Q']=live+24
    return out,bill
