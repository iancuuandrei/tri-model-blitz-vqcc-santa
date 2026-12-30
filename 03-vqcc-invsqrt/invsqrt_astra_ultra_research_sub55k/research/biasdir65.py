# SPDX-License-Identifier: Apache-2.0
"""Exact rank test for a removable fourth product in the first HO row.
Includes signed coordinate changes of the entire adder."""
from common import *
from time_span import Lin,pack
from collections import Counter
def table():
    d=np.arange(64,dtype=I)
    X=[d>>j&1 for j in range(6)]
    a,b,D,B,A,s=X
    m=(D&A)+2*(A&B)
    f=12+a+2*b+m-s*(1+2*m)
    old=(D&A)^s;h=(A&B)^s;p=h&b;r=p&(1-s)
    coded=a+old+2*(b^h)+4*(p^s^1)+8*(1-r)+16*r
    assert np.array_equal(f,coded)
    return X,f
def rank(X,M):
    L=Lin(0)
    for x in X:L.add(x&M)
    return len(L.b)
def reduce():
    X,F=table();one=(1<<64)-1
    V=[one]+[pack(k) for k in X]
    kept=[];hist=Counter()
    for delta in range(64):
        f=F+delta
        idx=f&1>0;mask=pack(f&1)
        W0=rank(V,mask)
        z=rank(V+[mask],one)-len(V)
        assert z==1
        for p in range(128):
            s=np.bitwise_count((np.arange(64,dtype=I)+64)&p).astype(I)&1
            q=(f*(1-2*s))%256
            T=[pack(q>>i&1)for i in range(1,8)]
            lb=z+rank(V+T,mask)-W0
            hist[lb]+=1
            if lb<=3:
                kept.append([delta,p,int(q.min()),int(q.max()),lb])
    print('rank lower',hist,'possible',len(kept),'head',kept[:10])
    write('biasdir65',dict(vectors=len(F),hist=hist,options=kept))
if __name__=='__main__':reduce()
