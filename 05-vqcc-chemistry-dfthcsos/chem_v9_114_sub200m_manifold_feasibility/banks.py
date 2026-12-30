# SPDX-License-Identifier: Apache-2.0
from run import *
from alias import arrange,initial
def affine_rank(z):
 H=len(z)//16
 h=np.arange(H)
 bits=np.stack([np.ones(H,int)]+[h>>i&1 for i in range(7)],axis=1).astype('u1')
 v=z.reshape(H,16,15,5)
 dx=v^np.concatenate([np.zeros_like(v[:,:,:1]),v[:,:,:-1]],axis=2)
 mixed=dx^dx[:,:1]
 return [rank(np.column_stack((bits,mixed[:,:,l].reshape(H,-1)))) for l in range(15)]
def xor_start(K,variant):
 q,e,w,o=obtain(15)
 A=len(q);H=(A+15)//16;B=w.shape[1]
 # All paired banks have the same xor at a given low address. Difference 16
 # ensures donor and recipient cannot share a rho, and preserves affine forms.
 pairs=[(h,h^16) for h in range(H) if h<(h^16)<H]
 used=[(h,h^16) for h in range(5)]+[(H-1,(H-1)^16)]
 rng=np.random.default_rng(114)
 weight=np.sum(np.sqrt(curvature(q,e,w,o)[N:]),axis=1)
 weight/=np.median(weight)
 sort=np.sort(weight.reshape(15,B),axis=1)
 value=np.pad(np.cumsum(sort**2,axis=1),((0,0),(1,0)))
 def slots(h):
  return np.arange(max(76,h*16),min(A,h*16+16),dtype=int)-N
 def counts(h):
  return np.bincount(slots(h)//B,minlength=15)
 if variant=='prefix':
  # Every h>=K is exactly X[h XOR 96] XOR X[32] XOR X[64].
  # At each pair, the lighter endpoint receives the common difference.
  total=np.zeros(15,int)
  used=[]
  for h in [64]+list(range(H-1,K-1,-1)):
   p=h^96
   def price(t):
    n=total+counts(t)
    return np.sum(value[np.arange(15),n]-value[np.arange(15),total]+.003*(n**3-total**3))
   if (h==H-1) or price(h)<price(p):a,b=h,p
   else:a,b=p,h
   used.append((a,b));total+=counts(a)
 ct0=sum(counts(a) for a,b in used)
 while len(used)<H-K+1:
  avoid={t for p in used for t in p}
  cand=[]
  for a,b in pairs:
   if a in avoid or b in avoid:continue
   for x,y in [(a,b),(b,a)]:
    z=counts(x)+ct0
    penalty=np.sum(value[np.arange(15),z]-value[np.arange(15),ct0]+.003*(z**3-ct0**3))
    cand.append((penalty,x,y))
  _,x,y=min(cand)
  used.append((x,y));ct0+=counts(x)
 dest=np.zeros(A-N,bool)
 for a,b in used:dest[slots(a)]=True
 order=np.arange(A-N);tie=order.copy()
 tie[dest]=((order[dest]+76)^(1536 if variant=="prefix" else 256))-76
 for k in range(15):
  take=np.arange(B*k,B*(k+1))
  place=take[np.argsort(~dest[take],kind='stable')]
  order[place]=take[np.argsort(weight[take])]
 assert np.min(tie)>=0 and np.max(tie)<A-N
 # The sparse shift lies in L12, changes with the low address, and makes
 # every receiving slot distinct even with all other columns shared.
 mask=np.zeros((16,75),'u1')
 if variant!='alias':
  mask[:,73]=1;mask[:,74]=np.arange(16)&1
 ab=np.zeros((16*H,75),'u1')
 ab[76:A]=q[76+order]
 if variant=='prefix':ab[:76]=q[:76]
 w=w.reshape(-1,w.shape[-1])[order].reshape(w.shape)
 w.reshape(A-N,-1)[dest]=0
 if variant=='joint':
  ht=curvature(q,e,np.load(inp15)['W'],o)
  v=np.full_like(ab,1e-19,dtype=float);v[76:A]=ht[76+order]
  ab=project(ab,signed(ab),v,15,30)
 def complete(x):
  z=ab.copy();z[76:A]=x[76:A]
  for a,b in used:z[a*16:a*16+16]=z[b*16:b*16+16]^mask
  return z
 p=complete(ab)[:A].copy();p[:76]=q[:76]
 assert np.array_equal(p[:76],q[:76])
 if variant=='alias':assert np.array_equal(p[N:],p[N+tie])
 return p,e,w,tie,mask,complete,used,order
def constrained(q,e,w,tie,mask,joint,steps):
 # Common change to the owner and every receiver. For the XOR shifted case
 # update the 73 unshifted columns. In joint mode, reopen the full L12 code.
 cur=q.copy();best=1e40;records=[];scale=.72
 ids=np.arange(len(tie));own=tie==ids
 for it in range(steps+1):
  value,g,h=tangent(cur[N:],e,w)
  records.append(2000*math.sqrt(value))
  if value>=best:
   cur=accepted.copy();scale*=.38;g,h=cache
  else:
   accepted=cur.copy();cache=g,h;best=value
  if it==steps:break
  ng=np.zeros_like(g);nh=np.zeros_like(h)
  np.add.at(ng,tie,g);np.add.at(nh,tie,h)
  ng=ng[tie];nh=nh[tie]
  ng[:,73:]=0
  u=signed(cur)
  a=np.clip(u[N:]-scale*(ng/nh).clip(-4,4),-32,31)
  if not joint:
   delta=np.rint(a)-u[N:]
   col=np.argmax(-ng*delta-.5*nh*delta**2,axis=1)
   cur[ids+N,col]=np.rint(a[ids,col]).astype(int)%128
  else:
   tgt=u.copy();ht=np.ones_like(tgt)
   tgt[N:]=a;ht[N:]=nh
   prop=project(cur,tgt,ht,15,30)
   cur[N+ids[own],:73]=prop[N+ids[own],:73]
   cur[N+ids[~own],:73]=cur[N+tie[~own],:73]
  assert np.array_equal(cur[N+ids[~own]],cur[N+tie[~own]]^mask[(N+ids[~own])%16])
 return accepted,records
def solve(K,variant):
 name=f'K{K}_{variant}'
 if Path(name+'.npz').exists():return
 q,e,w,tie,mask,complete,pairs,order=xor_start(K,variant)
 w=refit(q,e,w,10)
 if variant=='alias':
  q,hist=lift(q,e,w,0,30,4,tie=tie)
 else:q,hist=constrained(q,e,w,tie,mask,variant=='joint',4)
 w=refit(q,e,w,8)
 z=complete(q)
 assert np.array_equal(z[76:len(q)],q[76:])
 ranks=bankrank(z);ar=affine_rank(z)
 assert max(ar)<=K
 for a,b in pairs:assert np.array_equal(z[16*a:16*a+16]^z[16*b:16*b+16],mask)
 if variant=='prefix':
  zb=z.reshape(-1,16,75)
  assert np.array_equal(zb[K:],zb[np.arange(K,len(zb))^96]^zb[32]^zb[64])
  assert np.array_equal(q,z[:len(q)])
 out=audit(z,15 if variant=='joint' else 0)
 obs,o=summary(q,e,w)
 log('banks',artifact=name,K=K,variant=variant,actual_words=len(np.unique(q[76:],axis=0)),bank_ranks=ranks,affine_ranks=ar,output=out,pairs=pairs,dc=hist,**obs)
 np.savez(name,q=q,e=e,w=w,o=o,padded=z,order=order,mask=mask,tie=tie)
if __name__=='__main__':
 for variant in ['xor','joint','alias','prefix']:
  for k in ([65,70,74,75,78,80] if variant=='xor' else [65,70,75,80]):solve(k,variant)



