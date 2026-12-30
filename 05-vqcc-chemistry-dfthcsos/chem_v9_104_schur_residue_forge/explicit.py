# SPDX-License-Identifier: Apache-2.0
"""Independent, memory-bounded full BC normal block and physical tangent tests."""
from limits import cpu
cpu()
from fixtures import *
from schur_fast import derivatives,schur_numpy
from scipy.linalg import qr
from scipy.linalg.lapack import dpotrf,dpotrs
import time,json

def explicit(u,w,du,pairs):
    # Rotate copy coordinates for a nonsingular triangular gauge. The
    # removed infinitesimal rotations are exact nulls of the physical J.
    B,C=w.shape
    piv=qr(w.T,pivoting=True,mode='economic')[2][:C]
    w=w@np.linalg.qr(w[piv].T)[0]
    P=np.einsum('ip,iq->ipq',u,u).reshape(B,-1)
    X=w.T@P
    H=P@P.T
    A=X@X.T
    Z=P@X.T
    t=time.perf_counter()
    normal=np.empty((B*C,B*C),order='F')
    for j in range(B):
        normal[:,j*C:(j+1)*C]=(2*(H[:,j,None,None]*A+Z[j,None,:,None]*Z[:,None,:])).reshape(B*C,C)
    locked=(piv[:,None]*C+np.arange(C))[np.triu_indices(C,1)]
    normal[:,locked]=0
    normal[locked,:]=0
    normal[locked,locked]=1
    L,info=dpotrf(normal,lower=True,clean=False,overwrite_a=True)
    assert info==0 and np.shares_memory(L,normal),info
    factor_s=time.perf_counter()-t
    values=[]
    for lo in range(0,len(pairs),16):
        ix,k=pairs[lo:lo+16].T
        D=du[ix,k]
        Y=u[ix,:,None]*D[:,None,:]
        Q=(Y+Y.swapaxes(1,2)).reshape(len(ix),-1)
        g=w[ix]@X
        raw=2*((Q*Q).sum(1)*(g*g).sum(1)+(Q*g).sum(1)**2)
        cross=2*((Q@P.T)[:,:,None]*(g@X.T)[:,None,:]+(g@P.T)[:,:,None]*(Q@X.T)[:,None,:])
        rhs=cross.reshape(len(ix),-1).T
        rhs[locked]=0.
        sol,info=dpotrs(L,rhs,lower=True)
        assert info==0
        values.extend(raw-(sol*rhs).sum(0))
    return np.array(values),dict(dimension=B*C,normal_bytes=normal.nbytes,nulls_fixed=len(locked),
              factor_seconds=factor_s,full_seconds=time.perf_counter()-t,peak_bytes=peak())

def run(real):
    rng=np.random.default_rng(479)
    if real:
        with np.load(FILES['k212']) as f:
            w=f['w'][0]; e=f['edges']; u=f['u'][:len(w)]
    else:
        u=rng.normal(size=(8,9))
        w=rng.normal(size=(8,4))
        e=np.array([[(i-1)//2,i] for i in range(1,9)])
    u=u/np.linalg.norm(u,axis=1,keepdims=True)
    u,du=derivatives(u,e)
    t=time.perf_counter()
    S=schur_numpy(u,w,du)
    fast=time.perf_counter()-t
    mem=peak()
    pairs=np.indices(S.shape).reshape(2,-1).T
    values,m=explicit(u,w,du,pairs)
    selected=S[tuple(pairs.T)]
    rel=abs(values-selected)/np.maximum(abs(values),1e-30)
    m.update(tested=len(pairs),fast_seconds=fast,fast_peak_bytes=mem,max_relative=float(rel.max()),
             max_absolute=float(abs(values-selected).max()),worst=pairs[rel.argmax()].tolist())
    print(m,flush=True)
    return m

if __name__=='__main__':
    data={name:run(real) for name,real in (('synthetic',False),('k212',True))}
    Path('parity.json').write_text(json.dumps({'license':'# SPDX-License-Identifier: Apache-2.0',**data},indent=2))
    assert all(v['max_relative']<1e-9 for v in data.values())
