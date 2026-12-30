# SPDX-License-Identifier: Apache-2.0
"""Unrestricted 6-bit counterexample. Every symmetric matrix is a linear
combination of orbital projectors and normalized two-orbital sum projectors.
"""
from geometry88 import *
from atlas88 import resources,g0
import scipy.linalg as la
def data():
    k=335
    M=target()
    eig,U=la.eigh(M,subset_by_index=(D-k,D-1),driver='evr',check_finite=False)
    assert eig.min()>0
    Y=U.T[::-1]*np.sqrt(eig[::-1,None])
    assert np.max(abs(eig[::-1]-np.load('spectrum.npy')[:k]))<1e-10
    del U,M
    H=np.load('small.npz')['h1_thc']-56.5*S+beta*np.eye(N)
    p=H[ii,jj]*fac;off=ii!=jj
    # Regress off-diagonals on existing X, then add a single small correction.
    # The correction has Frobenius norm sqrt(0.002) and hence costs <=2 mHa.
    F=Y[:,off]
    z=np.linalg.solve(F@F.T+.002*np.eye(k),F@p[off])
    corr=p-z@Y
    corr[~off]=0
    norm=np.linalg.norm(corr)
    z=np.r_[z,norm/np.sqrt(.002)]
    Y=np.vstack([Y,corr/z[-1]])
    Hdiag=(p-z@Y)[~off]
    print('rank',k,'residual',norm,'diag',Hdiag.min(),Hdiag.max(),'offset',np.linalg.norm(z),flush=True)
    X=Y/fac
    W=X.copy();W[:,off]*=2
    for i in range(N):
        W[:,(ii==i)&(jj==i)]-=X[:,off&((ii==i)|(jj==i))].sum(1,keepdims=True)
    w=W.T[None].copy()
    o=z[None,:]
    U=np.zeros((D,N))
    U[np.arange(D),ii]=1;U[np.arange(D),jj]=1
    U/=np.linalg.norm(U,axis=1)[:,None]
    t=np.load('optimal_stiffness_tree.npy')
    q=words(np.vstack([np.eye(N),U]),t,6).astype('u1')
    assert set(np.unique(q))<={0,8,16}
    u=decode(q,t,6)
    maxerr=np.max(abs(u[N:]-U))
    q1=u[:N]
    assert maxerr<1.e-14
    path='sixbit_witness.npz'
    np.savez_compressed(path,angle_words=q,tree_edges=t,U=u[N:][None],W=w,H2_I=o+w.sum(1),**fixed)
    t,q,w,o=from_archive(path)
    h=hprime(u[N:],w,o)
    met=metric(t,q,w,o,6)
    qt,ot,it,gt,qmin=resources(1,D,k+1,6)
    r=dict(shape=[1,D,k+1],A=len(u),RC=k+1,effective_rank=k+1,archive_sha256=sha(path),diag_min=Hdiag.min(),diag_max=Hdiag.max(),offdiag_norm=np.linalg.norm(h-np.diag(np.diag(h))),max_vector_error=maxerr,words=np.unique(q),metrics=met,Q=qt,T_nl=ot+it+gt,score_without_any_loader=met['lambda_eff']*qt*(ot+it+gt),peak=peak())
    dump('witness.json',r);print(r,flush=True)
    assert met['chemistry_pass']
if __name__=='__main__':data()
