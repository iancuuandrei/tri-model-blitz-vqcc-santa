# SPDX-License-Identifier: Apache-2.0
"""Exact subspace relaxation, plus six-bit h-prime-specific tree search."""
from one88 import *
import scipy.linalg as la
def basis_screen(path):
    t,q,w,o=from_archive(path);bits=int(path.stem.split('_')[2])
    u=decode(q[N:],t,bits)
    P=pack(u)
    # Keep every column including any null QR completions. A completion can
    # only decrease the bound, and avoids inverting a singular normal matrix.
    Q,R=la.qr(P.T,mode='economic',pivoting=False,check_finite=False)
    qr_err=np.linalg.norm(P.T-Q@R)
    del P,R
    diag=np.linalg.norm(Q.T@Q-np.eye(Q.shape[1]))
    M=target()
    prod=Q.T@M
    B=prod@Q
    del prod
    sq=np.vdot(np.load('spectrum.npy'),np.load('spectrum.npy'))-np.vdot(B,B)
    assert sq>=-1.e-10 and diag<1.e-10 and qr_err<1.e-10
    return dict(bound_mHa=1000*np.sqrt(max(0,sq)),QR_residual=qr_err,orthogonal_error=diag,min_unique_rows=len(np.unique(np.round(u,12),axis=0)),dictionary_rows=len(u),sha=sha(path))
def search6(c):
    h=np.load('hprime_submission_base_11_127_'+str(c)+'.npy')
    ev,V=np.linalg.eigh(h)
    w=ev*ev;x=V.T**2;mass=w@x
    src=np.load(TREE);best=[];log=[]
    for seed in range(10):
        st=masked(mass,src,seed)
        t=improve(st,x,w,1,688+seed,52000,32)
        m=One(h,t,6)
        q=words(V.T,t,6)
        p=m.evaluate(q)
        best.append((p,seed,t))
    for p,seed,t in sorted(best)[:2]:
        m=One(h,t,6)
        q,hist=m.shl(37,26,.36)
        q,seq=m.polish(q,21)
        out=f'eigen_{c}_{seed}.npz'
        np.savez(out,q=q,t=t)
        v=dm.h1_thc_reconstruction_error(decode(q,t,6),h,np.zeros_like(h),0.,113,np.zeros((1,1)),np.zeros((1,1,N,N)))
        assert abs(v*1000-seq[-1])<1e-8
        log.append(dict(seed=seed,raw=p,shl=seq[0],polished=seq[-1],official_kernel_mHa=v*1000,trace=seq,archive=out,sha=sha(out),safe=check(t)[0]))
    print('H_prime',c,[(a['raw'],a['polished']) for a in log],flush=True)
    return dict(candidates=log,screen=[[v,s] for v,s,t in sorted(best)])
if __name__=='__main__':
    data=dict(tables={},eigen={})
    for path in sorted(Path('.').glob('shl_*_6_*.npz')):
        data['tables'][path.name]=basis_screen(path);print(path,data['tables'][path.name],flush=True)
        dump('subspace.json',data)
    for c in [42,37]:
        data['eigen'][str(c)]=search6(c);dump('subspace.json',data)
