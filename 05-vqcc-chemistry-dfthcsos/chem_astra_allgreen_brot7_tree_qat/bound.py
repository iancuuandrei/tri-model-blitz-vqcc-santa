# SPDX-License-Identifier: Apache-2.0
"""Optimistic fixed-word relaxation, using principal angles between two supergroups."""
import json
from scipy.linalg import qr,svd
from raw import *
from dual import makeY

def lower_bound(U,W,M):
    r,b,c=W.shape
    P=pack(U[...,None]*U[...,None,:]).reshape(r*b,-1)
    cut=(r//2)*b
    A=qr(P[:cut].T,mode='economic',check_finite=False)[0]
    B=qr(P[cut:].T,mode='economic',check_finite=False)[0]
    R,s,T=svd(A.T@B,full_matrices=True)
    A=A@R
    B=B@T.T
    left=A.T@M@A
    right=B.T@M@B
    cross=np.outer(s,s)
    assert cross.max()<1-1.e-9
    d=right.copy()
    d[:cut,:cut]-=cross*left
    d[:cut,:cut]/=np.sqrt(1.-cross**2)
    projected=(left*left).sum()+(d*d).sum()
    error=np.sqrt(max(0,float(np.vdot(M,M))-projected))
    # Reconstruct the residual to check the subtraction in the squared norm.
    cB=d.copy()
    cB[:cut,:cut]/=np.sqrt(1.-cross**2)
    cA=left-cross*cB[:cut,:cut]
    residual=M-A@cA@A.T-B@cB@B.T
    checked=np.linalg.norm(residual)
    assert abs(error-checked)<1.e-8
    ortho=max(np.linalg.norm(A.T@residual@A),np.linalg.norm(B.T@residual@B))
    assert ortho<1.e-8
    y=makeY(U,W)
    actual=np.linalg.norm(y.T@y-M)
    assert checked<=actual+1.e-8
    return dict(shape=W.shape,first_groups=r//2,two_block_lower_bound_mHa=1000*checked,
                formula_mHa=1000*error,largest_principal_cosine=float(s.max()),
                orthogonality_F=float(ortho),achieved_mHa=1000*actual)
if __name__=='__main__':
    M=np.load('reference.npz')['v']
    results={}
    for name in sys.argv[1:]:
        data=np.load(name+'-measured.npz',allow_pickle=False)
        U=data['U'];U/=np.linalg.norm(U,axis=-1,keepdims=True)
        results[name]=lower_bound(U,data['W'],M)
        print(name,results[name],flush=True)
        Path('bounds.json').write_text(json.dumps(results,indent=2)+'\n')
