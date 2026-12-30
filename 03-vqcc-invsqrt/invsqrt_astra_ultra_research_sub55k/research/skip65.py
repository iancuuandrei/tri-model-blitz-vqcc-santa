# SPDX-License-Identifier: Apache-2.0
"""All linear alternatives in the displayed live basis, frequency and outer-product checks."""
from frac_edge import *
from time_span import Lin
def skips():return np.memmap(BASE/'scratch/fz_skip.bin',mode='r',dtype='<u2',shape=(N,11))
def info(j,sl,par):
    a=skips()[:,j-7];w=zone()[:,sl,par]
    z=(w>>np.bitwise_and(a,15))&1
    idx=np.flatnonzero(z==0)
    # x4 may require a separate address update downstream.
    idx=idx[idx!=3]
    b=data()[idx]
    C=(a[idx]>>4).astype(I)
    D=b['org'].astype(I);v=(b['q'].astype(I)&127);v[idx==3]=0
    k=b['k'].astype(I);x=((D>>17)^1)&1
    sig=[x]+[(D>>(18-i))&1 for i in range(2,j+1)]
    X=[np.ones(len(b),I)]+sig+[(v>>i)&1 for i in range(7)]+[(k>>i)&1 for i in range(4)]
    return idx,C,X
def pack(a):return int.from_bytes(np.packbits(a,bitorder="little"),"little")
def analyze():
    all=[]
    for j in range(7,17):
        desc={'j':j}
        print(j,end=' ')
        for sl in [0,1,2,3]:
            q={}
            for par in (1,2):
                idx,c,X=info(j,sl,par)
                B=[pack(a) for a in X];v=pack(c);lin=Lin(len(idx));[lin.add(t) for t in B]
                mask=solve(B,v)
                pr=[]
                for name,xx in zip(['D','Q','K'],[j,7,4]):pass
                if sl==0:
                    print((par,len(idx),len(lin.b),mask),end=' ')
                q[par]=dict(count=len(idx),rank=len(lin.b),mask=mask)
            desc[sl]=q
        print(flush=True)
        all.append(desc)
    write('affine65',dict(rows=N,cost='fixed or free parity at cube3 angles, x4 relaxed, shifts outside 7 fixed to original policy',single=all))
if __name__=='__main__':analyze()
