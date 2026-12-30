# SPDX-License-Identifier: Apache-2.0
"""Fixed angular rows. Bound e2 after relaxing each W_r W_r^T to any real symmetric matrix."""
from chemistry import *
from scipy import linalg as la
import coupled as co
def run(key):
    path=ROOT/'exports'/f'{key}.npz'
    with np.load(path) as z:
        U=co.decode(z['angle_words'][N:],z['tree_edges'])
        W=z['W']
    r,b,c=W.shape
    P=co.proj(U).reshape(r,b,D)
    L=np.linalg.cholesky(P@tr(P))
    Z=np.linalg.solve(L,P).reshape(-1,D)
    del P
    A=tr(L)@W
    A=A@tr(A)
    K=Z@Z.T
    # The full row Gram is positive definite, so block corrections can
    # be lifted explicitly to a matrix with those compressed diagonals.
    inv=la.solve(K,np.eye(len(K)),assume_a='pos')
    solve_err=float(np.max(abs(K@inv-np.eye(len(K)))))
    assert solve_err<1.e-8
    K=K.reshape(r,b,r,b).transpose(0,2,1,3)
    inv=inv.reshape(r,b,r,b).transpose(0,2,1,3)
    M=np.load(ROOT.parent/'chem_v9_106_gpu_v9_locking_strike'/'M.npy',mmap_mode='r')
    def normal(A,k=K):
        return np.stack([((v@A)@tr(v)).sum(0) for v in k])
    def check(A):
        ZA=(A@Z.reshape(r,b,D)).reshape(-1,D)
        sq=0.
        f=np.empty_like(Z)
        for i in range(0,D,96):
            s=slice(i,i+96)
            E=M[s]-ZA[:,s].T@Z
            sq+=np.vdot(E,E)
            f[:,s]=Z@E.T
        R=f.reshape(r,b,D)@tr(Z.reshape(r,b,D))
        R=(R+tr(R))*.5
        lift=np.vdot(R,normal(R,inv))
        return R,dict(residual_mHa=1000*np.sqrt(sq),lower_mHa=1000*np.sqrt(max(0.,sq-lift)),lift_norm_mHa=1000*np.sqrt(max(lift,0.)),normal_residual=float(la.norm(R)))
    R,m=check(A)
    P=R.copy()
    rr=np.vdot(P,P)
    hist=[dict(m,steps=0)]
    for i in range(1,301):
        HP=normal(P)
        a=rr/np.vdot(P,HP)
        A+=a*P
        R-=a*HP
        R=(R+tr(R))*.5
        nxt=np.vdot(R,R)
        P=R+nxt/rr*P
        rr=nxt
        if i in (15,35,75,140,220,300):
            _,m=check(A)
            hist.append(dict(m,steps=i))
            print(key,i,m,peak(),flush=True)
            if m['residual_mHa']-m['lower_mHa']<.0005 or (m['lower_mHa']>20.5 and i>=35):break
    save(f'receipts/{key}_block.json',dict(file_sha256=sha(path),history=hist,gram_inverse_error=solve_err,rss=peak()))
if __name__=='__main__':
    for key in sys.argv[1:]:run(key)

