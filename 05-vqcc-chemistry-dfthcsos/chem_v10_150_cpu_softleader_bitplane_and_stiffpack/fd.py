# SPDX-License-Identifier: Apache-2.0
from chem150 import *
def check(name):
 f=inputs(name);truth=np.array(json.loads(Path('chem/stiff_'+name+'.json').read_text())['values']);t=np.load('chem/diag_'+name+'.npz')
 ww,C,S,beta,base=basis(f);u=vectors(f)
 X=xy(u,ww);E=residual(X,S)
 A=X@E;K=X@X.T
 h0,v0,U0,R0=h1(u,X,C,base)
 out=[]
 for k in [0,25,74]:
  for ix in [None,76+np.argmax(t['e2'][76:,k]),np.argmax(t['e1'][:76,k])]:
   true=truth[k,2:] if ix is None else np.array([t['e1'][ix,k],t['e2'][ix,k]])
   def val(h):
    q=f['angle_words'].astype(float);q[slice(None) if ix is None else ix,k]+=h*(64/np.pi)
    v=vectors({**f,'angle_words':q});Y=xy(v,ww);H,d,U,R=h1(v,Y,C,base)
    assert np.min(np.abs(dotrows(U.T,U0.T)))>.99
    dx=Y-X
    active=np.flatnonzero(np.any(dx,axis=1));Z=dx[active];M=X@Z.T;N=Z@Z.T
    dv=4*np.sum(A[active]*Z)+2*np.sum((Z@E)*Z)+2*np.sum(K[np.ix_(active,active)]*N)+2*np.sum(M[active]*M[active].T)+4*np.sum(M[active]*N)+np.sum(N*N)
    return np.array([np.sum(R*R)-np.sum(R0*R0),dv])
   h=1e-5
   while True:
    try:
     test=(16*(val(h)+val(-h))-(val(2*h)+val(-2*h)))/(12*h*h);break
    except AssertionError:
     h/=2
     assert h>1e-8
   err=np.max(abs(test-true)/np.maximum(abs(true),1e-3))
   print(name,k,ix,h,true,test,err,flush=True)
   out.append(dict(edge=k,row=ix,step=h,analytic=true,numerical=test,scaled_error=err))
 g.safe_dump_json(f'chem/fd_{name}.json',out)
for name in sys.argv[1:]:check(name)
