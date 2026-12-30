# SPDX-License-Identifier: Apache-2.0
"""Physical steered 4|7 emitter. Logical banks can alias physical addresses."""
from mixed import *
def inds(x):return list(ct._bits(int(x)))
def form(S,x):
 a=ct._solve(S,int(x))
 assert a is not None
 return int(a)
def split(x):return inds(x&((1<<128)-1)),int(x>>128)
def packbank(x):
 return int.from_bytes(np.packbits(x,bitorder='little').tobytes(),'little')
def alias(H,K):
 # The first K banks are unique. Extra selectors use the same low five
 # bank bits and alias the first or third group.
 assert 68<=K<=H<=100 and K<=96
 return np.array([h if h<K else (64+h%32 if h%32<K-64 else h%64) for h in range(H)])
class Emitter:
 def __init__(self,j):
  self.j=j
  self.em=kc.CircuitEmitter(J=j);self.start=11+7*j
  self.em.emit_sign_pair_cx()
  self.cleanup=[]
  self.out=lambda s:[11+(b//6)*7+b%6 for b in inds(s)]
  self.low={0:1<<128}
  li={128:65535}
  for i in range(4):
   self.low[1<<i]=1<<i
   li[i]=sum(((l>>i)&1)<<l for l in range(16))
  for m in range(1,16):
   if m in self.low:continue
   bit=m&-m
   w=self.cache(self.low[bit],self.low[m^bit])
   self.low[m]=1<<w
   li[w]=sum(int(l&m==m)<<l for l in range(16))
  self.L=ct._lookup(li)
 def lowform(self,x):return form(self.L,x)
 def cache(self,a,b):
  w=self.start+len(self.cleanup)
  assert w<128
  assert self.em.emit_product_to_target(*split(a),*split(b),w)==1
  self.cleanup.append((w,[(i,j) for i in inds(a) for j in inds(b)]))
  return w
 def pop(self,keep):
  while len(self.cleanup)>keep:
   self.em.emit_hmr_repair(*self.cleanup.pop())
 def write(self,s,a,b):self.em.emit_product_fanout(*split(a),*split(b),self.out(s))
 def linear(self,s,x):
  for w in self.out(s):self.em.emit_linear_xor(*split(x),w)
 def build(self,K,sol,allbanks):
  # Decode 32 pair labels from five low bank bits in 26 products.
  mon={0:1<<128}
  for i in range(5):mon[1<<i]=1<<(4+i)
  for m in range(1,32):
   if m not in mon:mon[m]=1<<self.cache(mon[m&-m],mon[m^(m&-m)])
  ind=[0]*32
  for i in range(32):
   for j in range(32):
    if i&j==i:ind[i]^=mon[j]
  # High group has at most 32 labels. Isolate those exceptional banks.
  ex=[]
  for i in range(K-64):
   if i==K-65 and allbanks:
    x=1<<10
    for z in ex:x^=z
   else:x=1<<self.cache(1<<10,ind[i])
   ex.append(x)
  # Z_i is supported exactly on the two banks of the pair. Flipping
  # its product permutes the entire high basis at the chosen low point.
  delta=[0]*K
  for i in range(32):
   z=ind[i]^(ex[i] if i<len(ex) else 0)
   mask=sum(1<<p for p,(_,_,fl,_,_) in zip(PS,sol) if i<len(fl) and fl[i])
   right=1<<self.cache(z,(1<<9)^self.lowform(mask))
   delta[i+32]=right;delta[i]=z^right
  delta[64:]=ex
  self.delta=delta
  return sum(any(int(x[2][i]) for x in sol) for i in range(len(sol[0][2])))
 def high(self,v):
  res=0
  for h in np.flatnonzero(v):res^=self.delta[int(h)]
  return res
 def project(self,R):
  lo=R[0]^R[0,0]
  assert not np.any(R^R[:,:1]^lo)
  for h,x in enumerate(R[:,0]):self.linear(x,self.delta[h])
  for l,x in enumerate(lo):self.linear(x,self.lowform(1<<l))
 def main(self,D,r,solved,allbanks):
  _,s,u,v,F,G,sol,t=solved
  K=len(D)
  nonempty=self.build(K,sol,allbanks)
  R=D.copy()
  helpers=[]
  for p,(_,groups,fl,ab,rank) in zip(PS,sol):
   for i in np.flatnonzero(fl):R[[i,i+32],p]=R[[i+32,i],p]
   h=[self.lowform(1<<p)]
   for c in range(1,len(ab)):
    w=self.cache(self.lowform(1<<p),self.high(groups==c))
    h.append(1<<w);h[0]^=1<<w
   helpers.append(h)
  # Off-point pairs read general linear combinations of the steered cache.
  low=np.arange(16)
  for i,fan in enumerate(s):
   U=self.high(G[:,i])^self.lowform(u[i])
   V=self.high(F[:,i])^self.lowform(v[i])
   a=G[:,i,None]^((u[i]>>low)&1).astype(np.uint8)
   b=F[:,i,None]^((v[i]>>low)&1).astype(np.uint8)
   for p,h,(_,groups,_,ab,_) in zip(PS,helpers,sol):
    for c,w in enumerate(h):
     if ab[c,2*i]:U^=w
     if ab[c,2*i+1]:V^=w
    a[:,p]^=ab[groups,2*i]
    b[:,p]^=ab[groups,2*i+1]
   self.write(fan,U,V)
   R^=(a&b).astype(np.uint32)*fan
  # Class constants absorb the exact quadratic cross terms a_i b_i.
  for p,h,(_,groups,_,_,_) in zip(PS,helpers,sol):
   for c,w in enumerate(h):
    rows=np.flatnonzero(groups==c)
    d=R[rows[0],p]^R[rows[0],0]
    self.linear(d,w);R[rows,p]^=d
   assert not np.any((R[:,p]^R[:,0])&((1<<t)-1))
  B=unpack(R[:,PS]^R[:,0,None],r)
  before=self.em.ccx_count
  def tail(fan,a,b,x,y):
   h=self.high(x);k=self.high(y)
   self.write(fan,self.lowform(1<<a)^k,self.lowform(1<<b)^h if b is not None else h)
   R[:,a]^=x.astype(np.uint32)*fan
   if b is not None:R[:,b]^=y.astype(np.uint32)*fan
   R[:,:]^=((x&y).astype(np.uint32)*fan)[:,None]
  l,m,o=PS
  for i in range(t,r,2):
   x,y,z=B[:,:,i].T
   if i+1<r:
    e,f,g=B[:,:,i+1].T
    tail(1<<i,l,m,x,y^f)
    tail(2<<i,l,o,e,g^z)
    tail(3<<i,o,m,z,f)
   else:
    tail(1<<i,l,m,x,y)
    tail(1<<i,o,None,z,z*0)
  self.project(R)
  self.pop(11)
  return dict(off_pairs=len(s),class_helpers=sum(len(h)-1 for h in helpers),merged_nonzero=nonempty,
    swap_masks=[packbank(x[2]) for x in sol],projected_bits=[x[0] for x in sol],
    point_ranks=[x[4] for x in sol],eliminated=t,tail_CCX=self.em.ccx_count-before,
    cache_and_off=before)
 def spill(self,data,r,ids,seed):
  # Only high banks 64..99 are needed. Build a prefix decoder starting
  # from q10, then refine until every exceptional address is distinguished.
  n=len(ids)
  if not n:return 0
  before=self.em.ccx_count
  tabs={0:1<<10}
  for bit in range(6):
   nxt={}
   for prefix,val in tabs.items():
    al=[a for a in range(len(data)) if a>=64 and a%64%(1<<bit)==prefix]
    if not any(h in ids for h in al):continue
    mask=1<<bit
    if all((h&mask)==0 for h in al):nxt[prefix]=val
    elif all(h&mask for h in al):nxt[prefix|mask]=val
    else:
     w=1<<self.cache(val,1<<(4+bit))
     nxt[prefix]=val^w;nxt[prefix|mask]=w
   tabs=nxt
  self.delta=[0]+[tabs[i%64] for i in ids]
  R=np.concatenate((np.zeros((1,16),np.uint32),data[ids]))
  s,u,v,F,G=cover(R,r,tuple(range(1,16)),seed)
  low=np.arange(16)
  for i,fan in enumerate(s):
   U=self.high(G[:,i])^self.lowform(u[i]);V=self.high(F[:,i])^self.lowform(v[i])
   self.write(fan,U,V)
   a=G[:,i,None]^((u[i]>>low)&1).astype(np.uint8)
   b=F[:,i,None]^((v[i]>>low)&1).astype(np.uint8)
   R^=(a&b).astype(np.uint32)*fan
  self.project(R)
  self.pop(11)
  return self.em.ccx_count-before
 def finish(self):
  self.pop(0)
  self.em.emit_sign_pair_cx()
  return kc.encode_kmb(self.em.ops,J=self.j)
def compile_mixed(p,n,r,K=None,seed=115,tries=2,swaps=24,search=2):
 t0=time.time();a,j=n.shape;H=(a+15)//16
 x=p^n
 assert not np.any(((x>>6)^(x>>5))&1) and r<=6*j
 D=np.zeros(H*16,np.uint32)
 for z in range(j):D[:a]|=(x[:,z].astype(np.uint32)&63)<<(6*z)
 assert D.max()<1<<r
 D=D.reshape(H,16)
 full=K is None
 if full:K=H if H<=77 else (72 if j==5 else 77)
 mp=alias(H,K)
 if not full:
  assert np.array_equal(D[mp].ravel()[:a],D.ravel()[:a])
  D=D[mp]
 assert len(np.unique(D[:K],axis=0))==K
 slots=128-(11+7*j)-11-(K-6-int(K==H))
 assert slots>=0
 plans=[solve(D[:K],r,cap,seed,tries,swaps,search) for cap in [min(18,3*(slots//3))]]
 plan=min(plans,key=lambda x:x[0])
 em=Emitter(j)
 detail=em.main(D[:K],r,plan,K==H)
 spill=em.spill(D^D[mp],r,list(range(K,H)) if full else [],seed+221)
 raw=em.finish()
 return dict(engine='steered_permutation_47',mode='strict_xor',ccx=em.em.ccx_count,
  K=K,shared=not full,r=r,spill_CCX=spill,tries=tries,swaps=swaps,search=search,elapsed_s=round(time.time()-t0,3),kmb=raw,**detail)
def table(A,J,r,K=None):
 w=load(A)
 if A==1219 or r<6*J:
  w=w&63
  for i in range(J):w[:,i::J]&=(1<<max(0,min(6,r-6*i)))-1
  w^=(w&32)<<1
 if K:
  ids=np.arange(A)
  w=w[16*alias((A+15)//16,K)[ids//16]+ids%16]
 return w


