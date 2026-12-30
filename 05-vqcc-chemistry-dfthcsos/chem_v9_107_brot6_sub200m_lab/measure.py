# SPDX-License-Identifier: Apache-2.0
from span6_solver import *
trsm=blas.scipy_cblas_dtrsm64_
trsm.argtypes=[ct.c_int]*5+[ct.c_int64,ct.c_int64,ct.c_double,ct.c_void_p,ct.c_int64,ct.c_void_p,ct.c_int64]
def white(U):
    try:
        L=np.linalg.cholesky((U@U.T)**2)
    except np.linalg.LinAlgError:
        # Distinct groups may reuse an atom. This branch is for terminal-only
        # projections and keeps a single copy of each independent direction.
        F=proj(U);r=0
        for p in F:
            for _ in range(2):p-=(F[:r]@p)@F[:r]
            nn=np.linalg.norm(p)
            if nn>1.e-10:F[r]=p/nn;r+=1
        return F[:r]
    F=proj(U);assert L.flags.c_contiguous
    trsm(101,141,122,111,131,*F.shape,1.,L.ctypes.data,len(L),F.ctypes.data,P)
    return F
def get(name):
    with np.load(name+'.npz') as f:
        e,w,b=f['tree_edges'],f['words2'],int(f['bits'])
    return e,w,b,decode(e,w,b)
def measure(name,extra=()):
    e,w,b,U=get(name);n=len(U);Q=white(U)
    ortho=0.;M=matrix();norm=float(np.vdot(M,M))
    rank=len(Q);caps=np.zeros(n);cross=np.zeros(n)
    for j in range(0,rank,96):
        q=Q[j:j+96]; z=q@Q.T
        z[np.arange(len(q)),j+np.arange(len(q))]-=1
        ortho=max(ortho,float(abs(z).max()))
        m=q@M
        cross[j:j+len(q)]=np.einsum('ij,ij->i',m,m)
        h=m@Q.T
        for offset,row in enumerate(h):
            k=j+offset
            caps[k]=2*(row[:k]@row[:k])+row[k]**2
    assert ortho<1.e-8
    rows={};ds=sorted(set([*sizes,n,*extra]))
    for d in ds:
        if d<=n and (d==n or rank==n):rows[str(d)]=[float(np.sqrt(norm-caps[:d].sum())*1e3),float(np.sqrt(norm-cross[:d].sum())*1e3)]
    data=dict(name=name,rank=rank,bits=b,maxword=int(w.max()),sha256=sha(name+'.npz'),orthogonality=ortho,span_and_one_sided_mHa=rows,peak_bytes=peak())
    log(data);save(name+'_span.json',data)
    return data
if __name__=='__main__':
    for name in sys.argv[1:]:measure(name)


