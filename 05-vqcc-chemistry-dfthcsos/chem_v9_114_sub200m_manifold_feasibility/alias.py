# SPDX-License-Identifier: Apache-2.0
from core import *
def initial(r,b,c):
 z=np.load(inp15 if r==15 else inp24)
 u=z['U'].copy();w=z['W'].copy()
 if r>24:
  # Extra groups start from held-out weak projectors or rotated random frames.
  rng=np.random.default_rng(114)
  extra=norm(rng.normal(size=(4,b,N)))
  if b<63:
   pick=np.argsort(np.linalg.norm(w,axis=2),axis=1)[:,::-1]
   extra=u[np.arange(24)[:,None],pick[:,b:]].reshape(-1,N)[:4*b].reshape(4,b,N)
   u=u[np.arange(24)[:,None],pick[:,:b]]
   w=w[np.arange(24)[:,None],pick[:,:b]]
  u=np.concatenate((u,extra));w=np.concatenate((w,np.zeros((4,b,24))))
 return u,w
def arrange(u,w,k,extra=0):
 # Banks 0..3 reserved, 4 and last are recipients unless an explicit partial request.
 r,b,_=u.shape;n=r*b;h=(76+n+15)//16;g=np.arange(n)//b
 sizes=np.bincount((np.arange(n)+76)//16,minlength=h)
 end=h-1 if sizes[-1]<16 else h
 bins=[np.flatnonzero((np.arange(n)+76)//16==t) for t in range(h)]
 holders=list(range(5,end))
 recv=[4]+([h-1] if end<h else [])
 if extra:
  if extra==sizes[-1]+4:
   recv.remove(4)
   free_tail=sizes[-1]
  else: free_tail=extra
  assert 0<free_tail<=sizes[-1]
  if free_tail==sizes[-1]: recv.remove(h-1)
  else: bins[h-1]=bins[h-1][free_tail:]
 y=Y(u,w).reshape(r,-1,D)
 weight=np.sqrt(np.sum((w@(y@T(y)))*w,axis=2)).ravel()
 weight=np.maximum(weight,1e-8)
 # Pick a balanced set of cheap recipient banks.
 counts=np.bincount(g[np.concatenate([np.zeros(0,dtype=int)]+[bins[t] for t in recv])],minlength=r)
 ordered=np.sort(weight.reshape(r,b),axis=1)
 costs=np.pad(np.cumsum(ordered**2,axis=1),((0,0),(1,0)))
 while len(holders)>k:
  def cost(t):
   nc=counts+np.bincount(g[bins[t]],minlength=r)
   if nc.max()>b-5:return 1e20
   return np.sum(costs[np.arange(r),nc]-costs[np.arange(r),counts])+np.sum(nc**3-counts**3)*np.median(weight)**2/180
  t=min(holders,key=cost);holders.remove(t);recv.append(t)
  counts+=np.bincount(g[bins[t]],minlength=r)
 # Source order within each sector. Reassign strong vectors between retained slots
 # so a shared projector best matches the weak recipient in the other group.
 take=np.zeros(n,bool);take[np.concatenate([np.zeros(0,dtype=int)]+[bins[t] for t in recv])]=True
 order=np.arange(n)
 for a in range(r):
  z=np.flatnonzero(g==a); z=z[np.argsort(weight[z])]
  order[(g==a)&take]=z[:counts[a]];order[(g==a)&~take]=z[counts[a]:]
 idx=np.arange(n)
 used=set()
 for t in sorted(recv,key=lambda a:-len(bins[a])):
  dst=bins[t]; choice=[]
  for s in holders:
   if s in used:continue
   donor=bins[s][(dst+76)%16]
   if np.intersect1d(g[dst],g[donor]).size:continue
   choice.append((np.mean(weight[order[donor]]),s,donor))
  _,s,donor=max(choice,key=lambda t:t[0])
  idx[dst]=donor;used.add(s)
 assert all(len(set(a))==b for a in idx.reshape(r,b))
 x=u.reshape(n,N)
 for it in range(2):
  for a in range(r):
   at=np.flatnonzero((g==a)&take)
   if not len(at):continue
   v=order[at];score=(x[v]@x[order[idx[at]]].T)**2*weight[v,None]**2
   order[at]=v[linear_sum_assignment(-score)[1].argsort()]
  for a in range(r):
   at=np.flatnonzero((g==a)&~take)
   at=at[np.isin(at,idx[take]) | (np.arange(len(at))%3==0)]
   if len(at)==0:continue
   v=order[at];score=np.zeros((len(v),len(v)))
   for j0,key in enumerate(at):
    dst=order[(idx==key)&take]
    if len(dst):score[:,j0]=(x[v]@x[dst].T)**2@(weight[dst]**2)
   order[at]=v[linear_sum_assignment(-score)[1].argsort()]
 u1=x[order[idx]].reshape(r,b,N)
 w1=w.reshape(n,-1)[order];w1[take]=0
 assert len(np.unique(idx))==16*k+extra
 return u1,w1.reshape(w.shape),idx,order,sorted(recv)
def optimize(u,w,tie,steps):
 # L-BFGS with approximate rowwise orbital and full copy-block inverse metric
 r,b,c=w.shape
 own,inv=np.unique(tie,return_inverse=True)
 x=u.reshape(-1,N)[own];nu=x.size
 def fold(z):
  a=np.zeros((len(own),z.shape[-1]))
  np.add.at(a,inv,z.reshape(len(inv),-1))
  return a
 def unpack(z):
  hat=norm(z[:nu].reshape(-1,N))
  return hat[inv].reshape(r,b,N),z[nu:].reshape(r,b,c)
 z=np.r_[x.ravel(),w.ravel()]
 hist=[];vals=[];last=None;rate=.48
 for it in range(steps+1):
  u,w=unpack(z);f,gu,gw,hu,yy=gh(u,w)
  if last is not None and f>last[0]:
   z=last[1]+.28*(z-last[1]);rate=.32;hist=[]
   continue
  vals.append(2000*math.sqrt(f))
  gu-=np.sum(gu*u,axis=2,keepdims=True)*u
  g=np.r_[fold(gu).ravel(),gw.ravel()]
  if last is not None:
   a=z-last[1];t=g-last[2]
   if a@t>1.e-25:
    hist.append((a,t,1/(a@t)))
    hist=hist[-6:]
  last=f,z,g
  q=g.copy();alph=[]
  for a,t,den in reversed(hist):
   v=(a@q)*den;alph.append(v);q-=v*t
  dh=fold(hu[...,None])
  q[:nu]/=np.maximum(dh,1e-10).repeat(N)
  H=np.stack([yy[l*c:l*c+c,l*c:l*c+c] for l in range(r)])
  q[nu:]=T(np.linalg.solve(H+np.eye(c)*1e-6,T(q[nu:].reshape(r,b,c)))).ravel()
  for (a,t,den),v in zip(hist,reversed(alph)):q+=a*(v-den*(t@q))
  z=z-rate*q;rate=min(1.,rate*1.12)
  z[:nu]=norm(z[:nu].reshape(-1,N)).ravel()
 return (*unpack(last[1]),vals)
def run(r,b,c,k,extra=0,steps=9):
 path=f'a{r}_{b}_{c}_{k}_{extra}'
 if Path('aliases.jsonl').exists() and any(json.loads(t)['artifact']==path for t in Path('aliases.jsonl').read_text().splitlines()):return
 u0,w0=initial(r,b,c)
 u,w,tie,order,recv=arrange(u0,w0,k,extra)
 ids=np.unique(tie)
 dummy=err(Y(u,w)) if c==w.shape[2] else None
 w=cov(u,w,c,8)
 u,w,curve=optimize(u,w,tie,steps)
 w=cov(u,w,c,8)
 final=err(Y(u,w))
 relaxed=relax(u,w,ids)
 assert np.array_equal(u.reshape(-1,N),u.reshape(-1,N)[tie])
 np.savez(path,U=u,W=w,tie=tie,order=order)
 log('aliases',shape=[r,b,c],K=k,unique=len(ids),partial=extra,zero_initial=dummy,conditional_init=curve[0],orbit=curve,grouped=final,mixed_all=relaxed[0],mixed_rc=relaxed[1],receivers=recv,artifact=path)
if __name__=='__main__':
 for k in [74,65,70,78,75,80]:
  for s in [(24,63,24),(15,95,29)]:
   run(*s,k)
 for k in [70,60,65,72]:
  for s in [(24,63,20),(28,63,20),(28,47,18)]:run(*s,k)
 run(15,95,29,69,1)
 run(24,63,24,69,8)




