# SPDX-License-Identifier: Apache-2.0
from common import *
from gl_general_153 import contract_general
from scipy.optimize import linear_sum_assignment
aim=3.91490025
def bits(x):return ((x[:,:,None]>>np.arange(6,dtype=np.uint8))&1).reshape(len(x),30)
def words(x):return x.reshape(-1,5,6)@np.array([1,2,4,8,16,96],np.uint8)
def synd(x,P):return np.bitwise_xor.reduce(x*P,axis=1)
def decoder(cost,P,k):
 # min-plus over 30 independent binary edits, packed traceback
 cols=np.arange(1<<k);idx=np.arange(len(cost))
 d=np.full((len(cost),1<<k),np.inf);d[:,0]=0
 path=np.zeros(d.shape,np.uint32)
 for j,p in enumerate(P):
  if not p:continue
  t=cols^p
  trial=d[:,t]+cost[:,j,None]
  use=trial<d
  d=np.minimum(d,trial);path=np.where(use,path[:,t]^(np.uint32(1)<<j),path)
 return d,path
def ranks(q,b,fb=2):
 prev,nxt=pair(q,b);z=prev^nxt
 _,f,_,_,l=contract_general(z[16*fb:],low_bits=4)
 return [len(l),len(f)]
def project(q,cost,b,last,k,fb,seed,trials=3):
 rng=np.random.default_rng(seed)
 prev,nxt=pair(q,b);x=bits(prev^nxt)
 c=sum(cost[:,5*i:5*i+5].reshape(-1,30) for i in range(b,last+1))
 c[:76]=np.where(c[:76]>0,.002,0.)
 c[:16*fb]=0
 A=len(q);H=(A+15)//16;hh=np.arange(A)//16;ll=np.arange(A)%16
 best=None
 for _ in range(trials):
  P=rng.integers(1,1<<k,30,dtype=np.uint16)
  pivot=np.argsort(np.median(c[76:],axis=0))[:k]
  P[pivot]=1<<np.arange(k)
  d,path=decoder(c,P,k)
  sy=synd(x,P)
  ind=np.arange(A)
  for rep in range(3):
   u=np.zeros(H,np.uint16);v=rng.integers(0,1<<k,16,dtype=np.uint16)
   labels=np.arange(1<<k,dtype=np.uint16)
   for step in range(7):
    arr=np.zeros((H*16,1<<k));arr[:A]=d[ind[:,None],(sy^v[ll])[:,None]^labels]
    u=arr.reshape(H,16,-1).sum(1).argmin(1).astype(np.uint16)
    arr[:A]=d[ind[:,None],(sy^u[hh])[:,None]^labels]
    vn=arr.reshape(H,16,-1).sum(0).argmin(1).astype(np.uint16)
    if np.array_equal(vn,v):break
    v=vn
   error=sy^v[ll]^u[hh];error[:16*fb]=0
   score=d[ind,error].sum()
   if best is None or score<best[0]:
    mask=path[ind,error];flips=((mask[:,None]>>np.arange(30))&1).astype(np.uint8)
    best=score,words(flips),P,v[ll]^u[hh]
 score,mask,P,target=best
 for i in range(b,last+1):q[:,5*i:5*i+5]^=mask
 assert np.array_equal(synd(bits(np.bitwise_xor(*pair(q,b))),P)[16*fb:],target[16*fb:])
 return dict(batch=b,last=last,k=k,fb=fb,cost=score,changed=np.count_nonzero(mask),core=ranks(q,b,fb),P=P.tolist(),target=target[:76].tolist())
def refit(f,specs,preserve=False,wit=55):
 t=h.fit_w_cpu(f,it=wit);q=f['angle_words'].copy()
 mask=np.zeros((76,75,6),bool)
 if preserve:
  # Constrained H1 tail deltas must survive intact. Allow warm-start offset fitting.
  mask[:,15:]=True
  t=h.fit_offset_cpu(t,it=18,aim_gap=aim)
 else:
  t=h.gap_retract_cpu(soft.soften_offset_cpu(t,.0025),aim)
  w,C,S,beta=native_inputs(t);X=h.tensor_X(h.decode_u(q[76:],t['tree_edges']),w)
  H=h.RAW['h']-56.5*S+beta*np.eye(76)-h.unpack_sym(C.ravel()@X)
  car=((q[:76]>>5)^(q[:76]>>6))&1
  og=soft.one_grid_car5_cpu(H,t['tree_edges'],car,share=.12,inner=35)
  for sp in specs:
   b=sp['batch'];fb=sp['fb'];lo=fb*16;sl=slice(5*b-5,5*b+5)
   if 'P' in sp:
    P=np.array(sp['P'],np.uint16)
    y=synd(bits(np.bitwise_xor(*pair(og,b))),P)^np.array(sp['target'],np.uint16)
    _,path=decoder(np.tile(4.**np.arange(6),(76,5)),P,sp['k'])
    flips=((path[np.arange(76),y][:,None]>>np.arange(30))&1).astype(np.uint8)
    og[lo:,5*b:5*b+5]^=words(flips)[lo:]
   else:og[lo:,sl]=q[lo:76,sl]
   mask[lo:,sl]=True
  q[:76]=og;t={**t,'angle_words':q}
 for rounds in (10,6):
  t=h.solve_h1_rows_cpu(t,protected_bit_mask=mask,rounds=rounds)
  t=h.gap_retract_cpu(h.fit_offset_cpu(t,it=16,aim_gap=aim),aim)
 return soft.rotate_copy_space_cpu(t,100)
def run(n,plan,fb=2):
 f=load(n);q=f['angle_words'].copy();cost=np.load(n+'.cost.npy')
 specs=[]
 for b,last,k in plan:
  sp=project(q,cost,b,last,k,fb,168+b,k<7 and 3 or 1)
  specs.append(sp)
  for i in range(b+1,last+1):assert np.array_equal(np.bitwise_xor(*pair(q,i)),np.bitwise_xor(*pair(f['angle_words'],i)))
 tag='A_'+n+'_'+''.join(str(b)+'k'+str(k) for b,last,k in plan)+'f'+str(fb)
 f={**f,'angle_words':q}
 m=h.eval_official_raw_fcidump(f);print(tag,'before',m,flush=True)
 t=refit(f,specs,n=='167')
 for sp in specs:
  assert ranks(t['angle_words'],sp['batch'],fb)==sp['core']
 post=h.eval_official_raw_fcidump(t)
 print(tag,'after',post,flush=True)
 np.savez(tag+'.npz',**t);dump(tag+'.route.json',dict(name=tag,base=n,pre=m,post=post,specs=specs))
if __name__=='__main__':
 for n in sys.argv[1:]:
  if n=='167':
   for pl in [[(13,14,2)],[(9,10,6),(11,12,6),(13,14,6)],[(6,8,8),(9,10,8),(11,12,8),(13,14,8)]]:run(n,pl)
  else:
   run(n,[(10,10,6),(12,12,6),(14,14,6)])
   if n=='11_127_37':run(n,[(14,14,6)],0)

