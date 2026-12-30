# SPDX-License-Identifier: Apache-2.0
"""A weight-independent two-body rejection test for a fixed discrete projection.
All allowed Y^T Y have image in the span of the rows P of packed projectors.
For an orthonormal probe V, the Frobenius norm of the component of M V
outside that span lower-bounds the optimized error. Test the residual directly.
"""
from wave141 import *
from scipy.linalg import cho_solve,solve_triangular
def probe(t):
    q,e,w,o=t
    u=f.co.decode(q[76:],e).reshape(*w.shape[:2],76)
    V=np.linalg.qr(f.factors(u,w).T,mode='reduced')[0]
    V/=max(1.,np.sqrt(np.linalg.norm(V.T@V,ord=np.inf)))
    Z=np.empty_like(V)
    for s in range(0,len(V),160):Z[s:s+160]=f.M_MMAP[s:s+160]@V
    return Z
def bound(t,Z):
    q,e,w,o=t
    u=f.co.decode(q[76:],e)
    P=f.co.proj(u)
    try:L=np.linalg.cholesky(P@P.T)
    except np.linalg.LinAlgError:return 0.
    # Subtract a numerical orthogonality correction using ||L^-1||_F
    # to bound the projection onto span(P) that leaked into R.
    R=Z-P.T@cho_solve((L,True),P@Z)
    nr=np.linalg.norm(R)
    if nr<=.02001:return 0.
    inv=solve_triangular(L,np.eye(len(L)),lower=True)
    return float(1000*max(0.,nr-np.linalg.norm(inv)*np.linalg.norm(P@R)))

