# SPDX-License-Identifier: Apache-2.0
from common import *
from scipy.optimize import minimize
def polish(f,it=160,target=19.9996):
 q=f['angle_words'];u=h.decode_u(q,f['tree_edges'])
 w,C,S,beta=native_inputs(f)
 X=h.tensor_X(u[76:],w);base=h.RAW['h']-56.5*S+beta*np.eye(76)
 ev=np.linalg.eigvalsh(base-h.unpack_sym(C.ravel()@X))
 gap0=h.ref.UPPER_ENERGY-h.RAW['core']+113*beta+.5*np.sum(C*C)
 db=0.
 for _ in range(10):
  gap=gap0+113*db+np.sum(abs(ev+db)-(ev+db))
  if abs(gap-3.91490025)<1e-10:break
  db+=(3.91490025-gap)/(113-2*np.sum(ev+db<0))
 t=f # the official symmetry shift is fixed
 m=h.eval_fast(t);print('beta',db,m,flush=True)
 if not m['pass'] or m['E_gap']>3.914901:t=f
 m=h.eval_fast(t)
 r,b,c=w.shape;Z=np.empty((r*b,h.D))
 for i in range(r):Z[i*b:(i+1)*b]=h.proj_u(u[76+i*b:76+(i+1)*b])
 Y=h.build_target(S)
 T=np.stack([(z@Y)@z.T for z in Z.reshape(r,b,-1)])
 del Z,Y
 K=((u[76:]@u[76:].T)**2).reshape(r,b,-1)
 group=K.reshape(r,b,r,b)[np.arange(r),:,np.arange(r),:]
 def inv(A,e):
  val,V=np.linalg.eigh(A)
  return (V/np.sqrt(val.clip(e))[:,None,:])@V.transpose(0,2,1)
 left=inv(group,0.01)
 right=inv(w.transpose(0,2,1)@group@w,2e-5)
 def grad(x):
  M=(x.transpose(0,2,1)@K).reshape(r*c,r*b)
  B=(M.reshape(-1,r,b).transpose(1,0,2)@x).transpose(1,0,2).reshape(r*c,-1)
  tx=T@x
  val=np.sum(B*B)-2*np.sum(tx*x)
  g=4*((B@M).reshape(r,c,r,b)[np.arange(r),:,:, :][np.arange(r),:,np.arange(r),:].transpose(0,2,1)-tx)
  return val,g
 ref=grad(w)[0]
 unit=C/np.linalg.norm(C,axis=1)[:,None]
 def proj(z):return z-(z@unit[:,:,None])*unit[:,None,:]
 def change(z):return proj(left@z.reshape(w.shape)@right)
 def pack(x):return {**t,'W':x,'H2_I':C+x.sum(1)}
 best=[1e9,w];history=[]
 def obj(z):
  x=w+change(z)
  val,g=grad(x);er=(val-ref+m['error_2']**2)*1e6
  wb=C+x.sum(1)
  l1=np.hypot(x,eps);l2=np.hypot(wb,eps)
  a=l1.sum(1)+l2
  lam=.25*np.sum(a*a)
  dl=.5*a[:,None,:]*(x/l1+(wb/l2)[:,None,:])
  actual=.25*np.sum((abs(x).sum(1)+abs(wb))**2)
  if er<399.993 and actual<best[0]:best[:]=actual,x
  p=max(0.,er-target**2)
  history.append((actual,er))
  return lam+pen*p*p,(left@proj(dl+2e6*pen*p*g)@right).ravel()
 z=np.zeros(w.size)
 for eps,pen,nit in [(1e-6,.003,it//3),(1e-7,.03,it//3),(1e-8,.3,it//3)]:
  res=minimize(obj,z,jac=True,method='L-BFGS-B',options=dict(maxiter=nit,ftol=1e-15,gtol=1e-9,maxcor=10))
  z=res.x;print('iter',res.nit,history[-1],best[0],flush=True)
 return pack(best[1])
if __name__=='__main__':
 for n in sys.argv[1:]:
  f=load(n);s=polish(f,300 if n=='167' else 60)
  p=soft.rotate_copy_space_cpu(s,300)
  m=h.eval_official_raw_fcidump(p);print(n,m,flush=True)
  np.savez(n+'p.npz',**p);dump(n+'.polish.json',m)


