# SPDX-License-Identifier: Apache-2.0
from chem150 import *
def correction(f,alpha):
 u=vectors(f);ww,C,S,beta,base=basis(f);I=u[:76];V=u[76:]
 X=xy(u,ww);n=ww.shape[2];G=X.reshape(11,n,D)
 H,v,U,R=h1(u,X,C,base)
 # Minimum projected H2 penalty among per-group rank-one update directions.
 r=np.linalg.solve(G@G.transpose(0,2,1)+np.eye(n)*1e-8,C.reshape(11,n,1)).squeeze(-1)
 r/=dotrows(r,C.reshape(11,n))[:,None]
 T=np.einsum('rk,rkd->rd',r,G)
 A=(V@U)**2;B=(V@I.T)**2
 K=(V@V.T)**2
 J=K.copy()
 J+=A@((I@I.T)**2)@A.T
 J-=A@B.T;J-=B@A.T
 grad=dotrows(V@R,V)-A@dotrows(I@R,I)
 D1=np.array([dotrows(V@t,V) for t in mat(T)])
 for i in range(11):
  sl=slice(127*i,127*i+127)
  for j in range(11):
   sr=slice(127*j,127*j+127)
   J[sl,sr]+=2*alpha*((T[i]@T[j])*K[sl,sr]+np.outer(D1[j,sl],D1[i,sr]))
 J.flat[::len(J)+1]+=1.e-7
 delta=-np.linalg.solve(J,grad)
 dw=delta.reshape(11,127,1)*r[:,None,:]
 return dw
def item(key):
 f=dict(np.load('chem/'+key+'.npz'))
 base=evaluate(f);best=(max(base['e1_mHa'],base['e2_mHa']),f,base)
 out=[]
 for a in [.2,.3,.45,.65,.13]:
  dw=correction(f,a)
  for frac in [1.,.85]:
   z={**f,'W':f['W']+dw*frac,'H2_I':f['H2_I']+dw.sum(1)*frac}
   m=evaluate(z)
   out.append([a,frac,m])
   loss=max(m['e1_mHa'],m['e2_mHa'])
   if (m["pass"] and not best[2]["pass"]) or (loss<best[0] and (m["pass"] or not best[2]["pass"])):best=loss,z,m
  if best[0]<19.3:break
 print(key,best[2],flush=True)
 g.safe_dump_json(f'chem/tune_{key}.json',dict(pre=base,post=best[2],trials=out))
 np.savez(f'chem/tune_{key}.npz',**best[1])
if __name__=='__main__':run(sys.argv[1:],item)


