# SPDX-License-Identifier: Apache-2.0
from chem150 import *
def deriv(q,tree,u,k):
 # Differentiate the active subtree, propagating two linear sensitivities.
 live={int(tree[k,0]),int(tree[k,1])}
 for a1,b1 in tree[k+1:]:
  if a1 in live:live.add(int(b1))
 cols=sorted(live)
 scale=np.linalg.norm(u[:,cols],axis=1)
 # recover signed post-edge values by undoing descendants
 v=u.copy()
 for j in range(74,k,-1):
  a1,b1=tree[j]
  if b1 not in live:continue
  t=q[:,j]*(np.pi/64)
  co,si=np.cos(t),np.sin(t)
  v[:,a1],v[:,b1]=v[:,a1]*co+v[:,b1]*si,v[:,b1]*co-v[:,a1]*si
 a1,b1=tree[k]
 du=np.zeros_like(u);du[:,a1]=-v[:,b1];du[:,b1]=v[:,a1]
 for j in range(k+1,75):
  a1,b1=tree[j]
  if b1 not in live:continue
  t=q[:,j]*(np.pi/64)
  co,si=np.cos(t),np.sin(t)
  du[:,a1],du[:,b1]=du[:,a1]*co-du[:,b1]*si,du[:,a1]*si+du[:,b1]*co
 ddu=np.zeros_like(u);ddu[:,cols]=-u[:,cols]
 assert np.max(abs(dotrows(du,u)))<1e-14 and np.allclose(dotrows(du,du),scale**2)
 return du,ddu,cols
def stiff(f,label):
 ww,C,S,beta,base=basis(f);u=vectors(f);q=f['angle_words'];tree=f['tree_edges']
 X=xy(u,ww);K=ww.shape[2];H,val,V,R=h1(u,X,C,base)
 I=u[:76];ri=dotrows(I@R,I);delta=val[:,None]-val
 np.fill_diagonal(delta,1)
 B=(ri[:,None]-ri)/delta
 adj=(V*ri)@V.T-R
 P=shape(I);Pgram=P@P.T
 E=residual(X,S)
 A=X@E
 XX=X@X.T
 wt=(ww@C.reshape(11,K,1)).reshape(-1)
 sq=(ww**2).sum(2).ravel()
 nz=np.array([dotrows(r@XX[t*K:(t+1)*K,t*K:(t+1)*K],r) for t,r in enumerate(ww)]).ravel()
 sizes=[];allcurv=[];diag1=[];diag2=[]
 print('start',label,g.peak_rss_bytes(),flush=True)
 for k in range(75):
  du,ddu,cols=deriv(q,tree,u,k)
  ids=np.flatnonzero(np.isin(idx,cols)|np.isin(jdx,cols));ii,jj=idx[ids],jdx[ids]
  F=np.empty((len(X),len(ids)));G=np.empty_like(F)
  J=np.empty(len(u));Y=np.zeros(len(u))
  # Independent one-body rotation curvatures.
  J[:76]=4*(val**2*dotrows(du[:76],du[:76])+val*(dotrows(du[:76]@R,du[:76])+dotrows(ddu[:76]@R,I)))
  for t,r in enumerate(ww):
   seg=slice(127*t,127*(t+1));sl=slice(76+127*t,76+127*(t+1));out=slice(t*K,(t+1)*K)
   z=u[sl];d=du[sl];g2=ddu[sl]
   fp=(d[:,ii]*z[:,jj]+d[:,jj]*z[:,ii])*mul[ids]
   gp=(g2[:,ii]*z[:,jj]+g2[:,jj]*z[:,ii]+2*d[:,ii]*d[:,jj])*mul[ids]
   F[out]=r.T@fp;G[out]=r.T@gp
   # Two-body angles also change the eigenvalues in the one-body loss.
   zV=z@V;dV=d@V;dl=2*zV*dV
   ff=dotrows(fp,fp)
   norm=dotrows(dl@Pgram,dl)+ff-4*dotrows(dl,(z@I.T)*(d@I.T))
   spec=2*(dotrows((zV*zV)@B,dV*dV)+dotrows((zV*dV)@B,zV*dV))
   J[sl]=2*(wt[seg]**2*(norm+spec)-2*wt[seg]*(dotrows(g2@adj,z)+dotrows(d@adj,d)))
   Y[sl]=nz[seg]*ff+dotrows(r@X[out][:,ids],fp)**2+dotrows(r@A[out][:,ids],gp)
   # Restricted ERI quadratic form, no D^2 scratch copy.
   if len(ids)==D: Y[sl]+=sq[seg]*dotrows(fp@E,fp)
   else:
    for lo in range(0,len(ids),512):
     ss=slice(lo,lo+512)
     Y[sl]+=sq[seg]*dotrows(fp@E[np.ix_(ids,ids[ss])],fp[:,ss])
  Y*=4
  # all rows on this edge varied by a common radian
  dh,ddh=np.zeros((2,D));dh[ids]=-C@F;ddh[ids]=-C@G
  Dv=V.T@mat(dh)@V
  dl=Dv.diagonal()
  d2l=(V.T@mat(ddh)@V).diagonal()+2*np.sum((Dv-np.diag(dl))**2/delta,axis=1)
  dr=(I.T*dl)@I-mat(dh)+(du[:76].T*val)@I+(I.T*val)@du[:76]
  c1=2*(np.sum(dr**2)+ri@d2l-np.sum(R*mat(ddh))+4*dl@dotrows(du[:76]@R,I)+2*val@(dotrows(ddu[:76]@R,I)+dotrows(du[:76]@R,du[:76])))
  FX=F@X[:,ids].T
  ef=0.
  for lo in range(0,len(ids),512):
   ss=slice(lo,lo+512)
   ef+=np.sum(dotrows(F@E[np.ix_(ids,ids[ss])],F[:,ss]))
  c2=4*(np.sum(XX*(F@F.T))+np.sum(FX*FX.T)+np.sum(A[:,ids]*G)+ef)
  allcurv.append([J.sum(),Y.sum(),c1,c2])
  diag1.append(J);diag2.append(Y);sizes.append(len(cols))
  if k%10==0:print(k,allcurv[-1],len(ids),g.peak_rss_bytes(),flush=True)
  del F,G,fp,gp
 del E
 np.savez('chem/diag_'+label+'.npz',e1=np.array(diag1).T,e2=np.array(diag2).T)
 g.safe_dump_json('chem/stiff_'+label+'.json',dict(order=['trace_e1','trace_e2','common_e1','common_e2'],units='Ha^2/rad^2',values=allcurv,tree=tree,sizes=sizes,peak=g.peak_rss_bytes()))
 return np.array(allcurv)
if __name__=='__main__':
 for name in sys.argv[1:]:
  if name.startswith('new'):f=dict(np.load('chem/'+name+'.npz'))
  else:f=inputs(name)
  stiff(f,name)
