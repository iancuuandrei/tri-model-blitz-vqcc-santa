# SPDX-License-Identifier: Apache-2.0
import os,ctypes as ct,sys,time,json,math,hashlib
from pathlib import Path
assert ct.windll.kernel32.SetProcessWorkingSetSizeEx(ct.c_void_p(-1),2**20,255000000,4)
os.environ['CUDA_VISIBLE_DEVICES']=''
for n in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
 os.environ[n]='1'
def peak():
 v=(ct.c_size_t*11)()
 assert ct.windll.psapi.GetProcessMemoryInfo(ct.c_void_p(-1),v,ct.sizeof(v))
 assert v[1]<300000000
 return v[1]
import numpy as np
from scipy.linalg import solve_triangular, eigvalsh
from scipy.optimize import linear_sum_assignment
start=time.perf_counter()
root=Path(__file__).resolve().parent
src=next(root.parent.glob('chem_v9_105_*'))
inp15=next(root.parent.glob('chem_v9_106_*'))/'exports/15_95_29_margin.npz'
inp24=src/'checkpoints/24_63_24.npz'
def sha(f):
 with open(f,'rb') as fp: return hashlib.file_digest(fp,'sha256').hexdigest()
M=np.load(src/'M.npy',mmap_mode='r')
ctx=np.load(src/'context.npz')
base,d,g0=ctx['base'],ctx['d'],float(ctx['g0'])
N=76
i,j=np.tril_indices(N)
D=len(i)
diag=np.where(i==j)[0]
sc=np.where(i==j,1.,np.sqrt(2.))
m2=float(np.einsum('ij,ij->',M,M))
def T(x):return x.swapaxes(-1,-2)
def norm(x):return x/np.linalg.norm(x,axis=-1,keepdims=True)
def pack(x):return x[...,i,j]*sc
def full(x):
 a=np.empty(x.shape[:-1]+(N,N))
 a[...,i,j]=a[...,j,i]=x/sc
 return a
def P(u):
 a=np.empty(u.shape[:-1]+(D,))
 x=u.reshape(-1,N); out=a.reshape(-1,D)
 for k in range(0,len(x),80):
  y=x[k:k+80];out[k:k+80]=y[:,i]*y[:,j]*sc
 return a
def Y(u,w):return (T(w)@P(u)).reshape(-1,D)
def err(y):
 s=0.
 for k in range(0,D,192):
  e=y[:,k:k+192].T@y-M[k:k+192];s+=np.vdot(e,e)
 return math.sqrt(s)*1e3
def log(file,**r):
 r.update(sec=round(time.perf_counter()-start,3),peak=peak())
 print(json.dumps(r),flush=True)
 with open(file+'.jsonl','a') as f:f.write(json.dumps(r)+'\n')
def cw(x,c):
 e,v=np.linalg.eigh(x)
 return v[...,-c:]*np.sqrt(e[...,None,-c:].clip(0))
def cov(u,w,c,sweeps,globalspan=False,tie=None,dummy=None):
 # conditional PSD in block orthonormal coordinates
 r,b,c0=w.shape
 pp=P(u); LL=np.linalg.cholesky((u@T(u))**2)
 z=T(LL)@w
 if c0!=c:z=cw(z@T(z),c)
 q=np.linalg.solve(LL,pp)
 del pp
 qt=q.reshape(-1,D)
 gram=(qt@qt.T).reshape(r,b,r,b).transpose(0,2,1,3)
 mt=np.empty((r,b,b))
 for k in range(r):
  mt[k]=(q[k]@M)@q[k].T
 del qt,q
 a=gram@z[None]
 for it in range(sweeps):
  for k in range(r):
   sk=a[k].transpose(1,0,2).reshape(b,r*c)
   z[k]=cw(mt[k]+z[k]@z[k].T-sk@sk.T,c)
   a[:,k]=gram[:,k]@z[k]
 w=np.linalg.solve(T(LL),z)
 return w
def relax(u,w,idx):
 # exact global PSD relaxation in the unique dictionary
 x=u.reshape(-1,N)[idx]
 b=(x@x.T)**2
 l=np.linalg.cholesky(b)
 p=P(x)
 v=np.empty_like(b)
 for a in range(0,len(x),112):
  v[a:a+112]=(p[a:a+112]@M)@p.T
 z=solve_triangular(l,v,lower=True)
 z=solve_triangular(l,z.T,lower=True)
 ev=eigvalsh(z).clip(0)
 return [float(1e3*math.sqrt(max(0,m2-f@f))) for f in [ev,ev[-len(w)*w.shape[-1]:]]]
def gh(u,w):
 # exact gradients of 1/4 ||Y.T Y - M||^2
 r,b,c=w.shape
 y=Y(u,w)
 a=y@y.T
 f=y@M
 value=.25*(m2+np.vdot(a,a)-2*np.vdot(y,f))
 f*=-1;f+=a@y
 g=f.reshape(r,c,D)
 gw=np.empty_like(w)
 gu=np.empty_like(u);hu=np.empty((r,b))
 for k in range(r):
  h=w[k]@g[k]
  gw[k]=P(u[k])@g[k].T
  gu[k]=2*(full(h)@u[k,:,:,None])[...,0]
  hu[k]=2*np.sum((w[k]@a[k*c:k*c+c,k*c:k*c+c])*w[k],axis=-1)
 return value,gu,gw,hu,a
def decode(q,e,amp=False):
 u=np.zeros((len(q),76));u[:,0]=1
 h=np.empty_like(q,dtype=float)
 co=np.cos(q*(np.pi/64));si=np.sin(q*(np.pi/64))
 for k,(a,b) in enumerate(e):
  h[:,k]=u[:,a];u[:,b]=u[:,a]*si[:,k];u[:,a]*=co[:,k]
 return (u,h) if amp else norm(u)
def metrics(y,w,o,v):
 h=base-full(o.ravel()@y)
 vals,V=np.linalg.eigh(h)
 row,col=linear_sum_assignment(-np.abs(v@V))
 E=v.T@(v*vals[col,None])-h
 gap=g0-2*vals.clip(max=0).sum()+.5*np.vdot(o,o)
 L=np.abs(vals).sum()+.25*np.sum((np.abs(w).sum(1)+np.abs(o+w.sum(1)))**2)
 return dict(e1=float(np.linalg.norm(E)*1e3),e2=err(y),gap=float(gap),Lambda=float(L),Leff=float(np.sqrt(gap*(2*L-gap))) if 0<gap<2*L else None)
if __name__=='__main__':
 for path in [inp15,inp24]:
  z=np.load(path);w=z['W'];u=z['U'];o=z['H2_I']
  if 'angle_words' in z:
   a=decode(z['angle_words'],z['tree_edges']);o=o-w.sum(1)
   print(np.max(abs(a[N:]-u.reshape(-1,N))))
   v=a[:N]
  else:v=np.linalg.eigh(base-full(o.ravel()@Y(u,w)))[1].T
  print(path,metrics(Y(u,w),w,o,v),peak(),time.perf_counter()-start,flush=True)
  W=cov(u,w,w.shape[-1],3)
  print('cov',peak(),time.perf_counter()-start,flush=True)
  print('gh',math.sqrt(gh(u,W)[0])*2000,peak(),time.perf_counter()-start,flush=True)
  print('span',relax(u,w,np.arange(len(w)*w.shape[1])),peak(),time.perf_counter()-start,flush=True)

