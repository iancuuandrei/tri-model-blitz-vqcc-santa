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
# SPDX-License-Identifier: Apache-2.0
 norm2=np.sum(C*C)
 right=inv(w.transpose(0,2,1)@group@w+0.5*C[:,:,None]*C[:,None,:],2e-5)
 gapbase=h.ref.UPPER_ENERGY-h.RAW['core']+113*beta
 def parallel(y):return (y@unit[:,:,None])*unit[:,None,:]
 def obj(z):
  y=w+left@z.reshape(w.shape)@right
  coef=(y@C[:,:,None]).reshape(-1)
  H=base-(u[76:].T*coef)@u[76:]
  vals,V=np.linalg.eigh(H);_,idx=h.linear_sum_assignment(-abs(u[:76]@V))
  V=V[:,idx];ev=vals[idx]
  R=(u[:76].T*ev)@u[:76]-H
  er1=np.sum(R*R)*1e6
  rest=gapbase+np.sum(abs(ev)-ev)
  ss=2*(3.91490025-rest)/norm2
  if ss<=.5:return 1e9+z@z,2*z
  s=np.sqrt(ss);yp=parallel(y)
  x=y+(1/s-1)*yp
  val,g=grad(x);er=(val-ref+m['error_2']**2)*1e6
  wb=C*s+x.sum(1)
  l1=np.hypot(x,eps);l2=np.hypot(wb,eps)
  a=l1.sum(1)+l2
  lam=.25*np.sum(a*a)+abs(ev).sum()
  dl=.5*a[:,None,:]*(x/l1+(wb/l2)[:,None,:])
  actual=.25*np.sum((abs(x).sum(1)+abs(wb))**2)+abs(ev).sum()
  if er<399.997 and er1<399.997 and actual<best[0]:best[:]=actual,x,s
  p=max(0.,er-target**2);p1=max(0.,er1-target**2)
  dx=dl+2e6*pen*p*g
  ds=np.sum(.5*a*wb/l2*C)-np.sum(dx*yp)/s**2
  dv=np.sign(ev)-ds*(np.sign(ev)-1)/(s*norm2)+4e6*pen*p1*np.sum((u[:76]@R)*u[:76],axis=1)
  dH=(V*dv)@V.T-4e6*pen*p1*R
  dc=np.sum((u[76:]@dH)*u[76:],axis=1)
  dy=dx+(1/s-1)*parallel(dx)-dc.reshape(r,b,1)*C[:,None,:]
  history.append((actual,er,er1,s))
  return lam+pen*(p*p+p1*p1),(left@dy@right).ravel()
 z=np.zeros(w.size)
 for eps,pen,nit in [(1e-7,.012,it//4),(2e-8,.055,it//4),(1e-9,.38,it//2)]:
  res=minimize(obj,z,jac=True,method='L-BFGS-B',options=dict(maxiter=nit,ftol=1e-15,gtol=1e-9,maxcor=14))
  z=res.x;print('iter',res.nit,history[-1],best[0],flush=True)
 x=best[1]
 return {**f,'W':x,'H2_I':C*best[2]+x.sum(1)}
if __name__=='__main__':
 p=polish(load('167K'),2400,19.99978)
 p=soft.rotate_copy_space_cpu(p,500)
 m=h.eval_official_raw_fcidump(p);print(m,flush=True)
 np.savez('167M.npz',**p);dump('167M.polish.json',m)




