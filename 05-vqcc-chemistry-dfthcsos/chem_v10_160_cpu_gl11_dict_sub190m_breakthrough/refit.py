# SPDX-License-Identifier: Apache-2.0
from chem150 import *
from scipy.optimize import minimize
def invroot(M,eps):
 ev,U=np.linalg.eigh(M)
 return (U*(np.maximum(ev,eps)**(-.5))[:,None,:])@U.transpose(0,2,1)
def fit_w(f,it):
 u=vectors(f)[76:];ww,C,S,beta,base=basis(f)
 Y=target(S)
 K=(u@u.T)**2;T=np.empty_like(K)
 # exact target projected into the pair basis
 Z=np.empty((len(u),D))
 for a0 in range(0,len(u),64):Z[a0:a0+64]=shape(u[a0:a0+64])
 for a0 in range(0,len(u),96):
  sl=slice(a0,a0+96);T[sl]=(Z[sl]@Y)@Z.T
 del Z,Y
 a,b0,n=ww.shape
 Kb=K.reshape(a,b0,-1);Tb=T.reshape(a,b0,-1)
 group=K.reshape(a,b0,a,b0)[np.arange(a),:,np.arange(a),:]
 left=invroot(group,2e-5);right=invroot(ww.transpose(0,2,1)@group@ww,2e-6)
 def change(z):return left@z.reshape(ww.shape)@right
 def loss(z):
  x=ww+change(z)
  xt=x.transpose(0,2,1)
  A=(xt@Kb).reshape(a*n,-1)
  B=(A.reshape(-1,a,b0).transpose(1,0,2)@x).transpose(1,0,2).reshape(a*n,a*n)
  v=xt@Tb
  yy=v.reshape(a,n,a,b0)[np.arange(a),:,np.arange(a),:]
  val=np.sum(B*B)-2*np.sum(xt*yy)
  grad=4*((B@A).reshape(a,n,a,b0)[np.arange(a),:,np.arange(a),:]-yy).transpose(0,2,1)
  return val,change(grad).ravel()
 z0=np.zeros(ww.size)
 ref0=loss(z0)[0]
 def fun(z):
  val,grad=loss(z)
  return (val-ref0)*1000,grad*1000
 res=minimize(fun,z0,method='L-BFGS-B',jac=True,options={'maxiter':it,'ftol':1e-14,'maxcor':8,'gtol':1e-9})
 x=ww+change(res.x)
 return {**f,'W':x,'H2_I':C.reshape(a,n)+x.sum(1)},dict(iterations=res.nit,nfev=res.nfev,difference=res.fun/1000,status=str(res.message))
def fit_offset(f,it):
 u=vectors(f);ww,C,S,beta,base=basis(f);X=xy(u,ww)
 P=shape(u[:76]);pp=P@P.T;Q=P@X.T;K=X@X.T
 start=C.copy()
 def evaluate_step(C):
  H,ev,V,R=h1(u,X,C,base)
  gap=ref.UPPER_ENERGY-(raw['core']-113*beta-(abs(ev).sum()-ev.sum())-.5*C@C)
  v=max(0.,3.915-gap)
  return np.sum(R**2)+v*v,ev,V,R,gap
 hist=[]
 for j in range(it):
  loss,ev,V,R,gap=evaluate_step(C)
  hist.append([float(loss),float(np.linalg.norm(R)*1e3),float(gap)])
  B=shape(V.T)@X.T
  L=B.T@Q
  M=K+B.T@pp@B-L-L.T
  grad=X@pack(R)-B.T@(P@pack(R))
  gradgap=C-(np.sign(ev)-1)@B
  if gap<3.915:
   M+=np.outer(gradgap,gradgap)
   grad-=(3.915-gap)*gradgap
  dz=np.linalg.solve(M+np.eye(len(grad))*1e-7,-grad)
  for r in range(14):
   updateC=C+dz*(.5**r)
   if evaluate_step(updateC)[0]<loss-1e-16:
    C=updateC;break
  else:break
 return {**f,'H2_I':C.reshape(len(ww),-1)+ww.sum(1)},dict(iterations=len(hist),history=hist,shift_norm=np.linalg.norm(C-start))
def optimize_fit(f,it=60,nc=12):
 t0=time.monotonic()
 pre=evaluate(f)
 f,info=fit_w(f,it)
 f,offset=fit_offset(f,nc)
 post=evaluate(f)
 assert abs(post['error_2']**2-pre['error_2']**2-info['difference'])<2e-10
 return f,dict(pre=pre,post=post,w_fit=info,offset_fit=offset,seconds=time.monotonic()-t0,peak=g.peak_rss_bytes())
def task(k):
 f=dict(np.load('chem/'+k+'.npz'))
 fitted,info=optimize_fit(f,120,24)
 print(k,info['pre'],info['post'],info['seconds'],info['peak'],flush=True)
 np.savez('chem/new_'+k+'.npz',**fitted)
 g.safe_dump_json('chem/refit_'+k+'.json',info)
if __name__=='__main__':run(sys.argv[1:],task)


