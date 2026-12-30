# SPDX-License-Identifier: Apache-2.0
from islands import *
def eliminate(rows,preferred=0):
 piv={}
 for row in rows:
  while row>1:
   j=row.bit_length()-1
   if j not in piv:piv[j]=row;break
   row^=piv[j]
  if row==1:return None
 sol=(preferred<<1)|1
 for j,row in sorted(piv.items()):
  if (row&sol).bit_count()%2:sol^=1<<j
 return sol>>1
def fitplane(delta,cost,free,p,low):
 # Exact affine syndrome completion on a masked high x low bank table.
 A=len(delta);H=(A+low-1)//low
 syn=(delta@p)&1
 active=(free&p).any(1)
 # represent one equation per mandatory cell plus a weighted independent extension
 vH=np.arange(A)//low;vL=np.arange(A)%low
 c=np.min(np.where(free&p,cost,np.inf),axis=1)
 rows=[(2<<int(i//low))^(2<<(H+int(i%low)))^int(syn[i]) for i in np.flatnonzero(~active)]
 z=eliminate(rows)
 if z is None:return
 u=np.array([(z>>i)&1 for i in range(H)],np.uint8)
 v=np.array([(z>>(i+H))&1 for i in range(low)],np.uint8)
 w=np.where(active,c,1e12)
 for _ in range(6):
  for a,b,y,t in [(vL,vH,v,u),(vH,vL,u,v)]:
   bal=np.bincount(b,weights=w*(1.-2.*(syn^y[a])))
   t[:]=(bal<0)
 target=u[vH]^v[vL]
 flip=(syn!=target)
 assert not np.any(flip&~active)
 return c[flip].sum(),target
def gfUV(x,free,cost,p,t):
 # systematic m=29. project target into the pivot column, then alternate
 # exact U rows (min cost flip) with V columns (all hard bits intersected).
 idx=np.flatnonzero(p)[0];keep=np.delete(np.arange(30),idx)
 off=np.zeros_like(x);off[:,idx]=t
 M=x^off;V=np.eye(30,dtype=np.uint8)[keep];V[:,idx]=p[keep]
 C=np.where(free&p,cost,np.inf);U=None
 ranks=[]
 for sweep in range(2):
  y=M.copy();bad=np.flatnonzero((M@p)&1)
  y[bad,np.argmin(C[bad],axis=1)]^=1
  U=y[:,keep]
  packed=np.ascontiguousarray(np.packbits(U,axis=1,bitorder='little')).view('<u4').ravel()
  # Systematic V contains identity columns. Only the remaining column is free.
  vv=int.from_bytes(np.packbits(V[:,idx],bitorder='little').tobytes(),'little')
  hard=np.flatnonzero(~free[:,idx])
  choices=eliminate(((int(packed[i])<<1)|int(M[i,idx]) for i in hard),vv)
  assert choices is not None
  V[:,idx]=[(choices>>i)&1 for i in range(29)]
  p[keep]=V[:,idx];C=np.where(free&p,cost,np.inf)
  got=(U@V)&1
  assert not np.any((got^M)&~free)
  ranks.append(int(np.count_nonzero(got^M)))
 return got^off,ranks
def complete(n,pct,low):
 f=load(n);q=f['angle_words'].copy()
 cost=np.load(n+'.cost.npy');rng=np.random.default_rng(168+low)
 stats=[];specs=[]
 for b in range(6,15):
  x=bits(np.bitwise_xor(*pair(q,b)))
  c=cost[:,5*b:5*b+5].reshape(-1,30)
  bound=np.quantile(c[76:],pct/100)
  free=c<=bound
  # all exact dead cells incl H1
  free|=c==0;free[:76]=True;c[:76]=np.minimum(c[:76],np.tile(4.**np.arange(6)*.0001,5))
  checks=[np.ones(30,np.uint8),np.tile(np.arange(6)<2,5).astype(np.uint8)]
  checks.extend(rng.integers(0,2,(10,30),dtype=np.uint8))
  choices=[]
  for p in checks:
   res=fitplane(x,c,free,p,low)
   if res is not None:choices.append((res[0],p,res[1]))
  row=dict(b=b,free=int(free.sum()),possible=len(choices),bound=bound)
  if choices:
   sc,p,t=min(choices,key=lambda a:a[0]);y,sweeps=gfUV(x,free,c,p,t)
   assert not np.any((x^y)&~free)
   q[:,5*b:5*b+5]^=words(x^y)
   row.update(cost=sc,flips=sweeps,check=p.tolist())
   specs.append(dict(batch=b,fb=0,k=1,P=p.tolist(),target=t[:76].tolist()))
  _,fan,_,_,act=contract_general(np.bitwise_xor(*pair(q,b)),low_bits=low.bit_length()-1)
  row.update(m=len(fan),L=len(act));stats.append(row)
 tag=f'BU_{n}_{pct}_{low}';print(tag,[(s['possible'],s['m']) for s in stats],flush=True)
 if specs:np.savez(tag+'.npz',**{**f,'angle_words':q})
 dump(tag+'.mask.json',dict(name=tag,base=n,low=low,pct=pct,stats=stats,specs=specs))
def refine(tag):
 r=read(tag+'.mask.json');n=r['base'];f=load(tag)
 pre=h.eval_official_raw_fcidump(f)
 # Keep H1 exact to avoid invalidating hard entries in the completion.
 t=refit(f,r['specs'],False)
 assert np.array_equal(t['angle_words'][76:,25:],f['angle_words'][76:,25:])
 post=h.eval_official_raw_fcidump(t);print(tag,post,flush=True)
 np.savez(tag+'r.npz',**t)
 dump(tag+'.route.json',dict(**r,pre=pre,post=post))
if __name__=='__main__':
 for n in names:
  for low in [16,8]:
   for pct in [15,20,25,30,35,38]:complete(n,pct,low)


