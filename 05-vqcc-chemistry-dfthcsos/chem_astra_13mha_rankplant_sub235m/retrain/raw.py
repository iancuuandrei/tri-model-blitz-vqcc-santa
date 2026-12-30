# SPDX-License-Identifier: Apache-2.0
"""Generate all numerical starting data from Google's two checked task inputs."""
import os,sys,hashlib
from pathlib import Path
import numpy as np
OFF=Path(os.environ.get("DFTHCSOS", Path(__file__).resolve().parents[2]/'data/official/verifiers/dfthcsos'))
sys.path.insert(0,str(OFF.parent))
from dfthcsos.scoreinfra import reference as ref, dfthc_math as math
n=76
i,j=np.tril_indices(n)
fac=np.sqrt(2.-(i==j).astype(float))
def pack(x):
    return x[...,i,j]*fac
def unpack(x):
    M=np.zeros(x.shape[:-1]+(n,n))
    M[...,i,j]=M[...,j,i]=x/fac
    return M
def raw(compact=False):
    verified=ref.check_fcidump()
    fixed=ref.load_fixed_shifts()
    t=ref.load_reference(verified)
    s=math.symmetric_from_lower(fixed['Hsym_lower'],n).astype(float)
    beta=float(fixed['H1_I'].item())-np.trace(s)*.5
    eye=np.eye(n)
    a=t['h1_thc']-56.5*s+beta*eye
    g0=ref.UPPER_ENERGY-t['ecore']+113*beta
    v=pack(t['tei'][i,j])*fac[:,None]
    v+=.5*(np.outer(pack(s),pack(eye))+np.outer(pack(eye),pack(s)))
    del t
    if compact:
        np.savez('reference.npz',v=v,a=a,g0=g0)
        print('Reconstructed checked integral target',v.shape,g0,flush=True)
        return
    d,p=np.linalg.eigh(v)
    order=d.argsort()[::-1]
    d,p=d[order],p[:,order]
    print('g0',g0, 'beta',beta, 'A', np.linalg.eigvalsh(a),'V',np.linalg.norm(d),d[:50],d[-4:])
    for rank in [150,200,224,250,280,300,320,350,380,400,405,430,480,500,600,700,800,1024,1280]:
        print('rank',rank,'tail',np.linalg.norm(d[rank:]),'ev',d[rank])
    print("first viable",np.where(np.cumsum(d[::-1]**2)[::-1] < .020**2)[0][0])
    np.savez('reference.npz',v=v,a=a,g0=g0,d=d,p=p)
if __name__=="__main__":raw('--compact' in sys.argv)
