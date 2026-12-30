# Astra 101. Adapted for variable shape and physical tail banks. See NOTICE.
# SPDX-License-Identifier: Apache-2.0
# Astra 94 adaptation of planes84.simple and search.
from follower93 import *
from leader import _gf2_nullspace as null
G87=[list(range(1,9)),list(range(9,16))]
def simple(X):
    H,L,m=X.shape;out=[]
    for j in range(0,m-1,2):
        u,v=([pack(w) for w in X[:,:,b].T] for b in [j,j+1])
        if L%2:
            out.append((3<<j,1,2,u[0],v[1]));u[1]^=v[1];v[0]^=u[0]
            I=[[1]+list(range(2,L)),[0]+list(range(2,L))]
        else:I=[list(range(L))]*2
        for arr,ls,s in [(u,I[0],1<<j),(v,I[1],2<<j)]:
            for a,b in zip(ls[::2],ls[1::2]):out.append((s,1<<a,1<<b,arr[a],arr[b]))
    if m%2:
        for i in range(0,L,2):out.append((1<<(m-1),1<<i,(1<<(i+1)) if i+1<L else 0,pack(X[:,i,-1]),pack(X[:,i+1,-1]) if i+1<L else 0))
    matcheck(X,out)
    return out,dict(m=m,L=L,codim=m*L-2*len(out),matrix_rank=m*L-len(null(X[1:].reshape(H-1,-1))))
def search(x,y,groups,seed=84,bw=16,tries=2,simple_only=False):
    A,idx,fan=coeffs(x,y)
    result=[]
    for i,cols in enumerate(groups):
        X=A[:,cols,:];m=len(idx);L=len(cols)
        dt=m//2+L-3
        dt-=((dt-L*m)&1)
        if simple_only or L*m<len(X):ps,info=simple(X)
        else:
            try:ps,info=solve84(X,list(range(dt,1,-2)),seed+i,bw,tries)
            except ValueError:ps,info=simple(X)
        result.append(dict(info,cols=cols,pairs=[(xor(fan,s),a,b,f,g) for s,a,b,f,g in ps],basis_weights=[s.bit_count() for s,a,b,f,g in ps]))
    return result


