# SPDX-License-Identifier: Apache-2.0
"""Signed, priced fade and shrink. All evaluations use actual packed float64 errors."""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
from fit import *
from dual import makeY
from initialize import exact_drop_masks
t.manual_seed(6841)
t.backends.cuda.matmul.allow_tf32=False
def priced(mask,mu,kappa=6.6e-6):
    # The objective in Fit is one quarter of ||E||^2. Scale both prices accordingly.
    mask=gpu(mask)
    def f(u,w,z,y):
        wa=(w.square()+1.e-12).sqrt()
        s=w.sum(1,True)
        a=wa.sum(1,True)
        sa=(s.square()+1.e-12).sqrt()
        term=a+.465*sa
        val=kappa/16*(term.square()-1.465**2*sa.square()).sum()+mu*.25*(mask*w.square()).sum()
        grad=kappa/8*(term*w/wa+(.465*term-1.465**2*sa)*s/sa)+mu*.5*mask*w
        return val,t.zeros_like(u),grad
    return f
def calc(u,w,M):
    Y=makeY(u,w)
    e=np.linalg.norm(Y.T@Y-M)
    s=np.abs(w.sum(1))
    pen=.25*np.sum((np.abs(w).sum(1)+.465*s)**2-(1.465*s)**2)
    return float(e),float(pen)
def loadvw(path):
    with np.load(path+'.npz',allow_pickle=False) as z:
        return (z['V'],z['W']) if 'V' in z else (z['u'],z['w'])
def savevw(name,u,w,M):
    u=u.astype(float)
    u/=np.linalg.norm(u,axis=2,keepdims=True)
    w=w.astype(float)
    err,pen=calc(u,w,M)
    np.savez(name+'.npz',V=u,W=w,err2=err)
    print('EXACT',name,w.shape,err,pen,flush=True)
    Path(name+'.json').write_text(json.dumps(dict(name=name,shape=w.shape,error_2=err,mixed_price_Ha=pen),indent=2))
    return u,w
