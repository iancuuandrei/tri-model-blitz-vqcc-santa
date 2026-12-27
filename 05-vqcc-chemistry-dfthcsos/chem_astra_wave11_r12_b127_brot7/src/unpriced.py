# SPDX-License-Identifier: Apache-2.0
"""Exact conditional minimization in each group at fixed rank, unpriced."""
from topology import *
from dual import pack
from scipy.linalg import solve_triangular
import time,sys
def unprice(src,tag,steps):
    z=np.load(src+'.npz');E=z['tree_edges'];q=z['angle_words'];W=z['w']
    U=decode_on(q,E)
    r,b,c=W.shape
    M=np.load('reference.npz')['v']
    P=U[:,:,i]*U[:,:,j]*fac
    Q,R=np.linalg.qr(P.transpose(0,2,1),mode='reduced')
    gram=Q.transpose(0,2,1)[:,None]@Q[None]
    target=Q.transpose(0,2,1)@M@Q
    B=R@W
    S=B@B.transpose(0,2,1)
    w=W.copy()
    start=time.monotonic()
    for k in range(steps):
        for j0 in range(r):
            a=gram[j0]
            prod=a@S@a.transpose(0,2,1)
            T=target[j0]-(prod.sum(0)-prod[j0])
            d,v=np.linalg.eigh(T)
            B[j0]=v[:,-c:]*np.sqrt(d[-c:].clip(0))
            S[j0]=B[j0]@B[j0].T
        if k in [0,4,19,49,99,steps-1]:
            for j0 in range(r):
                base=solve_triangular(R[j0],B[j0])
                u,_,v=np.linalg.svd(base.T@W[j0])
                w[j0]=base@u@v
            y=makeY(U,w)
            print(k+1,1000*np.linalg.norm(y.T@y-M),np.linalg.norm(w),time.monotonic()-start,flush=True)
            np.savez(tag+str(k+1)+'.npz',angle_words=q,tree_edges=E,w=w,bits=7)
if __name__=='__main__':unprice(sys.argv[1],sys.argv[2],int(sys.argv[3]))
