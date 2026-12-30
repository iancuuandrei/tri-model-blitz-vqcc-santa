# SPDX-License-Identifier: Apache-2.0
from core import *
lib=ct.CDLL(str(root/'quad.dll'))
Ip=ct.c_int;Vp=ct.c_void_p
lib.swap_rows.argtypes=[Ip]*4+[Vp]*5
lib.project.argtypes=[Ip]*4+[Vp]*3
lib.swap_rows.restype=lib.project.restype=None
def adr(*a):
 assert all(z.flags.c_contiguous for z in a)
 return [z.ctypes.data for z in a]
def signed(a):return ((a.astype(int)+32)%64-32).astype(float)
def encode(v,e,real=False):
 x=v.copy();a=np.empty((len(x),75))
 for t in range(74,-1,-1):
  p,c=e[t];th=np.arctan2(x[:,c],x[:,p])
  th=(th+np.pi/2)%np.pi-np.pi/2
  a[:,t]=th*(64/np.pi)
  x[:,p]=x[:,p]*np.cos(th)+x[:,c]*np.sin(th)
 if real:return a
 return (np.clip(np.rint(a),-32,31).astype(int)%128).astype('u1')
def quads(n):
 return np.ascontiguousarray((16*np.arange((n+15)//16)[:,None,None]+np.array([[0,1,8,9],[2,3,10,11],[4,5,12,13]]))[...,:].reshape(-1,4),dtype='i4')
def shuffle(q,h,b,head):
 n=len(q);pos=quads(n);idx=np.full(n,-1,'i4')
 for t,x in enumerate(pos):
  if x[-1]<n:idx[x]=t
 # Protect sensitive rays, then run joint sector-local exchanges.
 order=np.arange(n,dtype='i4')
 for a,c in [(0,76)]+[(s,s+b) for s in range(N,n,b)]:
  labels=idx[a:c];z=np.arange(a,c)
  ids=z[np.argsort(-np.sum(np.sqrt(h[a:c,head:]),axis=1))]
  free=z[labels<0]
  order[free]=ids[:len(free)]
  rest=z[labels>=0];rank=np.argsort(np.argsort(labels[labels>=0],kind='stable'),kind='stable')
  order[rest[np.argsort(rank%4)]]=ids[len(free):]
 x=q[order].copy();w=h[order].copy()
 lib.swap_rows(n,b,head,17000,*adr(pos,idx,order,x,w))
 assert np.array_equal(x,q[order]) and np.array_equal(w,h[order])
 assert np.array_equal(np.sort(order),np.arange(n))
 assert np.all(order[:N]<N) and np.all((order[N:]-N)//b==np.arange(n-N)//b)
 return order
def softer(q,h,head,zero):
 # Smooth sign of each bin bit by cubic interpolation. Products give parity.
 pos=quads(len(q));pos=pos[pos[:,-1]<len(q)]
 a=signed(q)[pos,head:].reshape(len(pos),4,-1,5)
 wt=h[pos,head:].reshape(a.shape)
 wt=wt/(np.min(wt,axis=1,keepdims=True)+1e-22)
 target=a+np.random.default_rng(114).uniform(-.27,.27,a.shape)
 def total(t):
  lo=np.floor(t).astype(int);v=t-lo
  grad=wt*(t-a);value=.5*np.sum(grad*(t-a))
  for bit in range(6):
   z=1.-2*((lo>>bit)&1);delta=1.-2*(((lo+1)>>bit)&1)-z
   x=z+delta*(v*v*(3-2*v))
   prod=x[:,0]*x[:,1]*x[:,2]*x[:,3]
   d=np.zeros_like(prod)
   if zero:
    value+=np.sum(1-prod[:,0]);d[:,0]=-1
   value+=np.sum(1-prod[:,1:]*prod[:,:-1])
   d[:,1:]-=prod[:,:-1];d[:,:-1]-=prod[:,1:]
   for l in range(4):
    grad[:,l]+=d*x[:,(l+1)%4]*x[:,(l+2)%4]*x[:,(l+3)%4]*delta[:,l]*(6*v[:,l]*(1-v[:,l]))
  return float(value),grad
 curve=[]
 for it in range(5):
  f,g=total(target);curve.append(f)
  target=np.clip(a+(target-a-g/(wt+18)).clip(-.49,.49),-32,31)
 curve.append(total(target)[0])
 t=signed(q);t[pos,head:]=target.reshape(len(pos),4,-1)
 return t,curve
def project(q,t,h,k,m):
 head=5*max(0,14-k)
 x=q.copy()
 lib.project(len(q),head,int(k==15),int(m==16),*adr(t,h,x))
 return x
def rank(a):
 b={}
 for r in a:
  v=int.from_bytes(r.tobytes(),'little')
  while v:
   p=v.bit_length()
   if p not in b:b[p]=v;break
   v^=b[p]
 return len(b)
def audit(q,k,m=30):
 assert np.all((q>>6)==((q>>5)&1))
 v=q.reshape(len(q),15,5)
 dx=v^np.concatenate([np.zeros_like(v[:,:1]),v[:,:-1]],axis=1)
 ix=np.arange(len(q));res=dx^dx[(ix//16)*16]
 pos=quads(len(q));pos=pos[pos[:,-1]<len(q)]
 if k:assert np.all(np.bitwise_xor.reduce(dx[pos,15-k:],axis=1)==0)
 ranks=[rank(res[:,a]) for a in range(15)]
 if k:assert max(ranks[-k:])<=m
 return ranks
def bankrank(q):
 # Zero-extended partial addresses are completed from their donor before calling.
 v=q.reshape(-1,16,15,5)
 dx=v^np.concatenate([np.zeros_like(v[:,:,:1]),v[:,:,:-1]],axis=2)
 mixed=dx^dx[:,:1]
 return [rank(mixed[:,:,k]) for k in range(15)]
def curvature(q,e,w,o):
 u,amp=decode(q,e,True)
 U=u[N:].reshape(*w.shape[:2],N)
 a=T(w)@((U@T(U))**2)@w
 mu=np.sum((w@a)*w,axis=-1).ravel()
 h=base-full(o.ravel()@Y(U,w));val,v=np.linalg.eigh(h)
 row,col=linear_sum_assignment(-np.abs(u[:N]@v))
 return np.maximum(1e-19,(np.pi/64)**2*amp**2*np.r_[.07*val[col]**2,4*mu][:,None])
def tangent(q,e,w):
 u,amp=decode(q,e,True)
 val,gu,gw,hu,yy=gh(u.reshape(*w.shape[:2],N),w)
 z=gu.reshape(-1,N);gt=np.empty_like(amp)
 co=np.cos(q*(np.pi/64));si=np.sin(q*(np.pi/64))
 for k in range(74,-1,-1):
  a,b=e[k]
  gt[:,k]=(np.pi/64)*amp[:,k]*(co[:,k]*z[:,b]-si[:,k]*z[:,a])
  z[:,a]=co[:,k]*z[:,a]+si[:,k]*z[:,b]
 ht=np.maximum(1e-20,hu.reshape(-1,1)*amp**2*(np.pi/64)**2)
 return val,gt,ht
def offsets(y,v):
 # Local offset least squares in the recomputed assignment, with ridge and
 # line search. No gap correction here: return actual measured gap.
 o=-y@d
 vp=P(v)
 yy=y@y.T
 ridge=1e-5
 def one(o):
  h=base-full(o@y)
  val,V=np.linalg.eigh(h)
  row,col=linear_sum_assignment(-np.abs(v@V))
  E=pack(h)-val[col]@vp
  return E,V[:,col].T
 for it in range(5):
  E,U=one(o)
  a=y@P(U).T;l=y@vp.T
  f=a@l.T
  H=yy-f-f.T+(a@(vp@vp.T))@a.T
  do=np.linalg.solve(H+np.eye(len(H))*ridge,y@E-a@(vp@E))
  for step in (1,.45,.16,.03):
   r=o+step*do;en,_=one(r)
   if en@en<E@E:o=r;break
  else:break
 return o
def summary(q,e,w):
 u=decode(q,e);y=Y(u[N:].reshape(*w.shape[:2],N),w)
 o=offsets(y,u[:N]).reshape(len(w),-1)
 return metrics(y,w,o,u[:N]),o
def table(r):
 z=np.load(inp15 if r==15 else inp24)
 w=z['W'];o=z['H2_I']
 e=np.load(inp15)['tree_edges'].copy()
 if r==15:
  q=z['angle_words'];o-=w.sum(1)
 else:
  u=z['U']
  v=np.linalg.eigh(base-full(o.ravel()@Y(u,w)))[1].T
  q=encode(np.vstack((v,u.reshape(-1,N))),e)
 return q,e,w,o

