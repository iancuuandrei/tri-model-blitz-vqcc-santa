# SPDX-License-Identifier: Apache-2.0
from masked import *
def rank(M):
 rows=np.packbits(M,axis=1,bitorder='little')
 piv={}
 for r in rows:
  t=int.from_bytes(r,'little')
  while t:
   j=t.bit_length()
   if j not in piv:piv[j]=t;break
   t^=piv[j]
 return len(piv)
def bestfit(Y,F,C,U):
 # For each column solve hard equations, extend in descending soft weight order.
 # This preserves the most expensive independent equations.
 masks=[int.from_bytes(row,'little') for row in np.packbits(U,axis=1,bitorder='little')]
 V=np.empty((U.shape[1],Y.shape[1]),np.uint8)
 order=np.argsort(np.where(F,-C,-np.inf),axis=0)
 for j in range(Y.shape[1]):
  piv={}
  for i in order[:,j]:
   t=(masks[i]<<1)|int(Y[i,j])
   while t>1:
    k=t.bit_length()-1
    if k not in piv:piv[k]=t;break
    t^=piv[k]
   if t==1 and not F[i,j]:return None
  z=1
  for k,t in sorted(piv.items()):
   if (z&t).bit_count()&1:z|=1<<k
  V[:,j]=[(z>>(k+1))&1 for k in range(len(V))]
 return V
def bank(Y,F,C):
 L,H=Y.shape
 # An even parity on low addresses with constant syndrome across all full banks
 # annihilates one mixed row. Allow a low-only offset for odd syndrome.
 rigid=~F.any(axis=0)
 basis=Y[:,rigid].T
 if len(basis) and rank(np.vstack([basis^basis[:1],np.ones(L,np.uint8)]))>=L:return
 for p in candidates[L]:
  val=(p@Y)&1
  locked=~np.any(F&p[:,None],axis=0)
  if np.any(locked) and val[locked].min()!=val[locked].max():continue
  bit=int(val[locked][0]) if np.any(locked) else int(val.mean()>.5)
  idx=np.flatnonzero(p)[0]
  off=np.zeros_like(Y);off[idx]=bit
  U=np.delete(np.eye(L,dtype=np.uint8),idx,axis=1)
  U[idx]=np.delete(p,idx)
  M=Y^off
  counts=[]
  for _ in range(2):
   V=bestfit(M,F,C,U);assert V is not None
   U=bestfit(M.T,F.T,C.T,V.T).T
   y=((U@V)&1)^off
   assert not np.any((y^Y)&~F)
   counts.append(int((y^Y).sum()))
  return y,counts
def mixed(M):return M[1:,1:]^M[:1,1:]^M[1:,:1]^M[:1,:1]
candidates={}
for L in (8,16):
 rng=np.random.default_rng(168)
 z=rng.integers(0,2,(64,L),dtype=np.uint8);z[:,0]=z[:,1:].sum(1)%2
 candidates[L]=[np.ones(L,np.uint8)]+[p for p in z if p.any()]
def runbank(n,L,pct):
 f=load(n);q=f['angle_words'].copy();cost=np.load(n+'.cost.npy')
 stats=[];A=len(q)//L*L
 for b in range(6,15):
  x=bits(np.bitwise_xor(*pair(q,b)))[:A]
  c=cost[:A,5*b:5*b+5].reshape(-1,30)
  free=c<=np.quantile(c[76:],pct/100)
  y=x.copy();done=[]
  for j in range(30):
   a=x[:,j].reshape(-1,L).T;mask=free[:,j].reshape(-1,L).T
   if rank(mixed(a))<L-1:continue
   res=bank(a,mask,c[:,j].reshape(-1,L).T)
   if res is None:continue
   mat,flips=res
   r=rank(mixed(mat))
   if r==L-1:continue
   y[:,j]=mat.T.ravel();done.append([j,r,flips])
  assert not np.any((x^y)&~free)
  q[:A,5*b:5*b+5]^=words(x^y)
  _,fan,_,_,act=contract_general(np.bitwise_xor(*pair(q,b)),low_bits=L.bit_length()-1)
  stats.append(dict(b=b,planes=done,L=len(act),m=len(fan),changed=int((x^y).sum())))
 tag=f'bank_{n}_{pct}_{L}'
 print(tag,sum(len(s['planes']) for s in stats),[s['m'] for s in stats],flush=True)
 dump(tag+'.bank.json',dict(name=tag,base=n,low=L,pct=pct,stats=stats))
 if pct==25 and L==16:np.savez(tag+'.npz',**{**f,'angle_words':q})
if __name__=='__main__':
 for n in names:
  for pct in [25,15,20,30,35,38]:
   for low in [16,8]:runbank(n,low,pct)

