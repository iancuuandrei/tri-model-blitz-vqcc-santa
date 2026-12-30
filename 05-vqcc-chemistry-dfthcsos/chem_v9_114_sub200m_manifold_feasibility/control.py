# SPDX-License-Identifier: Apache-2.0
from run import *
from alias import optimize
from banks import affine_rank
ctrl=inp15.parent.parent/'checks/b2joint_3.npz'
def calibrated():
 z=np.load(ctrl)
 assert sha(ctrl)=='883d8f82e521f81ef00304b161b7f7307e07a176385ba38eb4d77c7f18920664'
 q,e,w=z['angle_words'],z['tree_edges'],z['W']
 o=z['H2_I']-w.sum(1)
 return q,e,w,o
def physics(q,e,w,h,k):
 # Smooth low constraints from the first update, recomputing the full H2
 # gradient inside the continuous relaxation. Smooth interpolation has zero
 # derivative at each integer, so use deterministic sub-bin dither.
 head=5*max(0,14-k)
 pos=quads(len(q));pos=pos[pos[:,-1]<len(q)]
 a=signed(q)
 x=a.copy()
 x[:,head:]+=np.random.default_rng(128).uniform(-.18,.18,x[:,head:].shape)
 x=np.clip(x,-32,31)
 trace=[]
 for it in range(3):
  f,g,H=tangent(x[N:],e,w)
  data=x[pos,head:].reshape(len(pos),4,-1,5)
  lo=np.floor(data).astype(int);v=data-lo
  grad=np.zeros_like(data)
  loss=0.
  for bit in range(6):
   z=1.-2*((lo>>bit)&1)
   dif=1.-2*(((lo+1)>>bit)&1)-z
   t=z+dif*(v*v*(3-2*v))
   prod=np.prod(t,axis=1);ds=np.zeros_like(prod)
   if k==15:
    loss+=np.sum(1-prod[:,0]);ds[:,0]=-1
   loss+=np.sum(1-prod[:,1:]*prod[:,:-1])
   ds[:,1:]-=prod[:,:-1];ds[:,:-1]-=prod[:,1:]
   for l in range(4):
    grad[:,l]+=ds*t[:,(l+1)%4]*t[:,(l+2)%4]*t[:,(l+3)%4]*dif[:,l]*(6*v[:,l]*(1-v[:,l]))
  trace.append([2000*math.sqrt(f),float(loss)])
  ht=h*.5
  gt=ht*(x-a)
  ht[N:]=H;gt[N:]=g
  # Price small-amplitude checks on the scale of their cheapest row.
  mu=.25*np.min(ht[pos,head:],axis=1,keepdims=True)
  gt[pos,head:]+=mu*grad.reshape(len(pos),4,-1)
  ht[pos,head:]+=mu*16
  x=a+np.clip(x-a-.28*(gt/ht).clip(-1,1),-.49,.49)
  x=np.clip(x,-32,31)
 return x,trace
def trial(r,k,m=30,phys=False):
 q,e,w,o=calibrated() if r==24 else obtain(15)
 name=f'control_{r}_{m}_{k}'
 if Path(name+'.npz').exists():return
 head=5*max(0,14-k)
 h=curvature(q,e,w,o)
 order=shuffle(q,h,w.shape[1],head)
 w=w.reshape(-1,w.shape[-1])[order[N:]-N].reshape(w.shape)
 q=q[order];h=h[order]
 t,trace=physics(q,e,w,h,k) if phys else softer(q,h,head,k==15)
 p=project(q,t,h,k,m)
 audit(p,k,m)
 w=refit(p,e,w,9)
 final,hist=lift(p,e,w,k,m,6 if phys else 4)
 w=refit(final,e,w,8)
 ranks=audit(final,k,m)
 rec,o=summary(final,e,w)
 log('controls',artifact=name,shape=list(w.shape),k=k,m=m,head=head,ranks=ranks,
    soft=trace,physical=phys,dc=hist,changed=int(np.sum(final!=q)),**rec)
 np.savez(name,q=final,e=e,w=w,o=o,order=order)
def longer(r,k):
 z=np.load(f'a{r}_{95 if r==15 else 63}_{29 if r==15 else 24}_{k}_0.npz')
 name=f'long_{r}_{k}'
 if Path(name+'.npz').exists():return
 u,w,tie=z['U'],z['W'],z['tie']
 series=[]
 for it in range(2):
  u,w,crv=optimize(u,w,tie,21)
  w=cov(u,w,w.shape[2],10)
  series.append(crv)
 a,b=relax(u,w,np.unique(tie))
 assert np.array_equal(u.reshape(-1,N),u.reshape(-1,N)[tie])
 log('more',artifact=name,shape=list(w.shape),K=k,curves=series,grouped=err(Y(u,w)),mixed_all=a,mixed_rc=b)
 np.savez(name,U=u,W=w,tie=tie)
def stats():
 # Bare PSD and shape cost envelopes.
 import sys
 sys.path.insert(0,str(src.parent.parent/'data/official/verifiers/dfthcsos/scoreinfra'))
 import costs_prepare as cp
 ev=eigvalsh(M);ev.sort()
 receipt=[]
 for r,b,c in [(15,95,29),(24,63,24),(24,63,20),(28,63,20),(28,47,18)]:
  cost=cp.SpinFreeData_V1(N=N,R=r,B=b,C=c,chi=10,beta=7)
  Tn=int(cost.outer_state_prep()+cost.inner_state_prep()+cost.givens_rotations())
  both=[cost.outer_state_prep_qubit_cost(),cost.inner_state_prep_qubit_cost()]
  Q=35+sum(int(u['persistent']) for u in both)+max(82,*[int(u['temporary']) for u in both])
  limits={str(v):math.ceil(.5*(2e8/v/Q-Tn))-1 for v in [46.786179592526,46.86,46.95]}
  receipt.append(dict(shape=[r,b,c],Q=Q,T=Tn,pmax=limits,threshold=2e8/(Q*(Tn+2*2745)),price2745at4686=46.86*Q*(Tn+2*2745),PSDrank=float(np.linalg.norm(ev[:-r*c])*1000)))
 q,e,w,o=calibrated()
 u=decode(q,e)
 score=metrics(Y(u[N:].reshape(*w.shape[:2],N),w),w,o,u[:N])
 assert abs(score['e2']-22.663114606409)<1e-8
 z=np.load(inp24)
 assert abs(err(Y(z['U'],z['W']))-13.471874613499)<1e-8
 log('stats',cost=receipt,control=score,inputhash={str(f):sha(f) for f in [src/'M.npy',src/'context.npz',inp15,inp24,ctrl,Path(cp.__file__)]})
if __name__=='__main__':
 stats()
 trial(24,15,30,True);trial(15,15,30,True)
 trial(24,15,16,True)
 for k in [2,4,6,8,10,12]:trial(24,k)
 for r in [15,24]:longer(r,74)

