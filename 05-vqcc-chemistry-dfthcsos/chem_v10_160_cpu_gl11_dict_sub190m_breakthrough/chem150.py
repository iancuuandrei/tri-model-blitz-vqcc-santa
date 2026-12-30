# SPDX-License-Identifier: Apache-2.0
from common150 import *
import gc
from dfthcsos.scoreinfra import dfthc_math as dm, reference as ref
from dfthcsos.verify import native_inputs,passes_accuracy
from scipy.optimize import linear_sum_assignment
raw=dict(np.load('chem/raw.npz'))
assert str(raw['sha'])==ref.FCIDUMP_SHA256==g.sha256_file(ref.PACKAGED_FCIDUMP)
assert g.sha256_file('chem/eri.npy')==json.loads(Path('chem/raw.json').read_text())['eri']
idx,jdx=np.tril_indices(76); D=len(idx)
mul=np.where(idx==jdx,1.,np.sqrt(2.))
def pack(X):return X[...,idx,jdx]*mul
def mat(z):
 r=np.empty(z.shape[:-1]+(76,76))
 r[...,idx,jdx]=r[...,jdx,idx]=z/mul
 return r
def shape(u,v=None):
 if v is None:v=u
 return np.einsum('ij,ik->ijk',u,v)[:,idx,jdx]*mul if len(u)<100 else (u[:,idx]*v[:,jdx])*mul
def dotrows(a,b):return np.einsum('ij,ij->i',a,b)
def inputs(name):
 path=b/'release/submission.npz' if name=='148' else c/('11_127_'+name)/'candidate.npz'
 f=dict(np.load(path))
 assert all(np.array_equal(f[k],v) for k,v in ref.load_fixed_shifts().items())
 if name!='148':assert np.array_equal(f['tree_edges'],np.load(path.parent/'tree.npy'))
 return f
def vectors(f):
 u=dm.reconstruct_u_vectors(f['angle_words'].astype(float)/64,f['tree_edges'])
 return u/np.linalg.norm(u,axis=1)[:,None]
def xy(u,ww):
 X=np.empty((ww.shape[0]*ww.shape[2],D))
 for i,r in enumerate(ww):
  z=u[76+i*len(r):76+(i+1)*len(r)]
  X[i*len(r.T):(i+1)*len(r.T)]=r.T@shape(z)
 return X
def target(S):
 er=np.load('chem/eri.npy',mmap_mode='r')
 T=np.empty((D,D))
 I=pack(np.eye(76));s=S[idx,jdx]
 for i in range(0,D,80):
  sl=slice(i,i+80)
  T[sl]=er[sl]
  T[sl]+=.5*(I[sl,None]*s+s[sl,None]*I)
  T[sl]*=mul[sl,None]*mul
 return T
def residual(X,S):
 Y=target(S)
 for i in range(0,D,128):
  sl=slice(i,i+128);Y[sl]=X[:,sl].T@X-Y[sl]
 return Y
def h1(u,X,C,base):
 H=base-mat(C@X)
 val,V=np.linalg.eigh(H);a,b0=linear_sum_assignment(-np.abs(u[:76]@V))
 assert np.array_equal(a,np.arange(76))
 V=V[:,b0];val=val[b0]
 R=(u[:76].T*val)@u[:76]-H
 return H,val,V,R
def basis(f):
 ww,C,S,beta=native_inputs(f)
 base=raw['h']-.5*113*S+beta*np.eye(76)
 return ww,C.ravel(),S,beta,base
def evaluate(f,u=None):
 ww,C,S,beta,base=basis(f)
 if u is None:u=vectors(f)
 X=xy(u,ww)
 H,val,V,R=h1(u,X,C,base)
 er1=dm.h1_thc_reconstruction_error(u[:76],raw['h'],S,beta,113,C.reshape(len(ww),-1),mat(X).reshape(len(ww),-1,76,76))
 assert abs(er1-np.linalg.norm(R))<1e-10
 E=residual(X,S)
 er2=float(np.linalg.norm(E))
 del E
 lam1=np.abs(val).sum();lam=float(lam1+dm.lambda_h2(ww,C.reshape(len(ww),-1)))
 gap=float(ref.UPPER_ENERGY-(raw['core']-113*beta-(lam1-val.sum())-.5*C@C))
 ok=bool(0<gap<=2*lam)
 z=dict(error_1=er1,error_2=er2,e1_mHa=er1*1000,e2_mHa=er2*1000,Lambda=lam,E_gap=gap,lambda_eff=float(np.sqrt(gap*(2*lam-gap))) if ok else None,gap_in_domain=ok)
 z['pass']=bool(ok and passes_accuracy(z))
 return z
def update(f,**kw):
 d={**f,**kw}
 d['U']=vectors(d)[76:].reshape(*d["W"].shape[:2],76)
 return d
if __name__=='__main__':
 for name in ('35','37','148'):
  f=inputs(name)
  z=evaluate(f);print(name,z,g.peak_rss_bytes(),flush=True)
  g.safe_dump_json(f'chem/base_{name}.json',z)


