# SPDX-License-Identifier: Apache-2.0
"""Search projection identities of the next deferred sign at the actual
t=12 inverse interface. Include affine mixtures of residual and divisor."""
from common import *
from time_span import Lin,pack
from highcut import cut
from itertools import combinations
def support(t):
    q,u,h,r=cut()
    addr=(q&127)|(((r&1023)>>(10-t))<<7)
    a,j=np.unique(addr,return_index=True)
    assert np.array_equal(h[j][np.searchsorted(a,addr)]&3,h&3)
    return 7+t,a,h[j]&3
def affine(X,y):
    K=Lin(len(y),True)
    K.add((1<<len(y))-1,-1)
    for i,c in enumerate(X):K.add(pack(c),i)
    return K.answer(pack(y))
def gaps(n,a,y):
    LUT=np.full(1<<n,-1,I);LUT[a]=y
    out=[]
    for d in range(1,1<<n):
        idx=(a<(a^d))&(LUT[a^d]>=0)
        x=a[idx];w=LUT[x]^LUT[x^d]
        sol=affine([x>>j&1 for j in range(n)],w)
        if sol is not None:out.append((d,len(w),sol))
    return out
def run():
    doc={}
    for t in (1,2,3,4):
        n,a,z=support(t)
        for mask in (1,2,3):
            y=(np.bitwise_count(z&mask)&1).astype(I)
            g=gaps(n,a,y);D=set(h[0]for h in g)
            H=[(i,j)for i,j in combinations(sorted(D),2)if i^j>j and i^j in D]
            print(n,len(a),mask,len(D),len(H),'points',g[:5],flush=True)
            doc[f'{t}_{mask}']=dict(variables=n,count=len(a),gaps=g,planes=H[:100],family=len(H))
    write('wildw21',dict(coverage=N,forms=doc))
if __name__=='__main__':run()
