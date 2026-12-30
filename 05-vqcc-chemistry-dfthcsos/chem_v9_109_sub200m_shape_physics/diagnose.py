# SPDX-License-Identifier: Apache-2.0
"""Fixed-span relaxations and exact packed replay of external comparison points."""
from transfer import *
import scipy.linalg as la
def restriction(u,w):
    r,b,c=w.shape
    # Build basis of the entire dictionary. Even fully mixed PSD coefficients cannot beat this.
    p=np.empty((r,b,D))
    for k in range(r):
        p[k]=atoms(u[k])
    p=p.reshape(-1,D)
    gram=p@p.T
    l=np.linalg.cholesky(gram)
    del gram
    for k in range(0,D,96):
        p[:,k:k+96]=la.solve_triangular(l,p[:,k:k+96],lower=True,check_finite=False)
    m=matrix()
    core=np.empty((len(p),len(p)))
    for k in range(0,len(p),96):
        core[k:k+96]=(p[k:k+96]@m)@p.T
    del m,p
    # Y restricted to that whitened dictionary.
    x=np.empty((r,c,r*b))
    for k in range(r):
        x[k]=w[k].T@l[k*b:(k+1)*b]
    del l
    x=x.reshape(r*c,r*b)
    val=la.eigvalsh(core,check_finite=False,driver='evd')
    ff=norm2-np.vdot(val[-r*c:].clip(0),val[-r*c:].clip(0))
    # With current copy span, allow arbitrary mixing across all blocks.
    q=la.qr(x.T,mode='economic')[0]
    reduced=q.T@core@q
    gg=norm2-np.vdot(reduced,reduced)
    rank=1000*np.linalg.norm(eig[r*c:])
    return dict(rank=rank,all_projectors=1000*sqrt(ff),all_copies=1000*sqrt(gg),
                incoherent_mHa2=float(1e6*ff-rank*rank),parameters=r*(75*b+b*c-c*(c-1)//2))
def diagnostics():
    rows=[]
    for r,b,c in [(24,63,24),(24,63,22),(20,63,26),(28,47,28),(15,95,29)]:
        if (r,b,c)==(24,63,22):
            p=P/'checkpoints/24_63_22.npz'
            assert sha(p)==json.loads(p.with_suffix('.json').read_text())['sha256']
            with np.load(p) as z:
                u,w=unit(z['U']),z['W']
                meta=dict(chem(ymat(u,w),w,z['H2_I']),source='105/24_63_22',sha256=sha(p))
        else:
            u,w,meta=source(r,b)
        assert w.shape==(r,b,c)
        row=dict(shape=[r,b,c],origin=meta,**restriction(u,w),peak_RSS=peak())
        rows.append(row)
        print(row,flush=True)
        save('diagnostics.json',rows)
if __name__=='__main__': diagnostics()
