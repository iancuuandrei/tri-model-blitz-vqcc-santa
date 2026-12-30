# SPDX-License-Identifier: Apache-2.0
from logical36 import *
def shortened(w):
    g,h,data,r=convert(w)
    live=X.copy();q=[];old=[]
    for i,(l,k) in enumerate(g):
        d=matrix(live)
        z=data[6+i]
        if reduce_by(d,z)[0]==0:continue
        L=solve(d,ls(data,l));R=solve(d,ls(data,k))
        assert (ls(live,L)&ls(live,R))==z
        q.append((L,R));live.append(z);old.append(i)
    o=[solve(matrix(live),y) for y in Y]
    assert len(live)==r
    check(q,o)
    return q,o,live,old
if __name__=='__main__':
    found=[]
    for i,w in enumerate(witnesses()):
        if convert(w)[-1]>=21:continue
        gates,out,signals,order=shortened(w)
        found.append(dict(ix=i,gates=gates,output=out,order=order))
        print('VERIFIED',len(gates),i,gates,out,order,flush=True)
    save('shortened',dict(candidates=found,count=len(found),truth=INV),scope='Boolean linear removal including re-encoding all downstream operands. No physical width or phase claim.')
