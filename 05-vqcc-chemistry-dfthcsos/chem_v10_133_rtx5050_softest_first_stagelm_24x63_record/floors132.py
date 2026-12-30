# SPDX-License-Identifier: Apache-2.0
"""Optimistic residuals for a fixed FeMoCo angle table, measured in FP64."""
from chemistry import *
from scipy import linalg as la
import coupled as co
def project(P,h):
    G=P@P.T
    lmin=float(la.eigvalsh(G,subset_by_index=(0,0))[0])
    assert lmin>1e-14,lmin
    a=la.solve(G,P@h,assume_a='pos')
    res=a@P-h
    stationarity=float(la.norm(P@res))
    # With positive G, the squared suboptimality of any least-squares
    # coefficient vector is at most ||P r||^2 / lambda_min(G).
    optimistic=np.sqrt(max(0.,float(res@res)-stationarity**2/lmin))*1000
    return dict(rows=len(P),minimum_gram_eigenvalue=lmin,normal_residual=stationarity,residual_mHa=1000*float(la.norm(res)),optimistic_mHa=float(optimistic))
def compute(key):
    path=ROOT/'exports'/f'{key}.npz'
    raw=Chemistry()
    with np.load(path) as z:
        q=z['angle_words'];e=z['tree_edges'];w=z['W']
    v=co.decode(q,e)
    h=pack(raw.base)
    P=co.proj(v)
    y=(tr(w)@P[N:].reshape(*w.shape[:2],D)).reshape(-1,D)
    Hfix=project(np.vstack((P[:N],y)),h)
    Hfree=project(P,h)
    U=P[N:]
    K=U@U.T
    L=la.cholesky(K,lower=True)
    Q=la.solve_triangular(L,U,lower=True)
    orth=float(abs(Q@Q.T-np.eye(len(Q))).max())
    assert orth<1e-9
    M=np.load(ROOT.parent/'chem_v9_106_gpu_v9_locking_strike'/'M.npy',mmap_mode='r')
    T=Q@(M@Q.T)
    vals,B=la.eigh(T,overwrite_a=True)
    keep=min(len(vals),len(y))
    f=np.sqrt(np.maximum(0.,vals[-keep:]))[:,None]*(B[:,-keep:].T@Q)
    # Direct residual, accumulated in small slabs for numerical stability.
    sq=0.
    for j in range(0,len(M),96):
        d=f[:,j:j+96].T@f-M[j:j+96]
        sq+=float(np.vdot(d,d))
    e2=1000*math.sqrt(sq)
    out=dict(file_sha256=sha(path),e1_fixed_W=Hfix,e1_free_W=Hfree,e2_optimistic_mHa=e2,global_rank_cap=keep,orthogonality=orth,rss=peak())
    print(key,out,flush=True)
    save('receipts/'+key+'_floors.json',out)
if __name__=='__main__':
    for key in sys.argv[1:]:compute(key)

