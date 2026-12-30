# SPDX-License-Identifier: Apache-2.0
from lock import *
def lift(q,e,w,k,m,steps=4,tie=None):
 # Reproject the residual gradient onto the allowed whole table; select
 # independent rows/quads, with a full physical acceptance check on every batch.
 cur=q.copy();best=1e40;records=[];scale=.83
 row=np.arange(len(q)-N)
 if tie is None:
  unit=np.arange(len(q));pos=quads(len(q));pos=pos[pos[:,-1]<len(q)]
  unit[pos]=pos[:,:1]
  unit=unit[N:]
  if k==0:unit=row.copy()
 else:unit=tie
 for it in range(steps+1):
  value,g,h=tangent(cur[N:],e,w)
  records.append(2000*math.sqrt(value))
  if value>=best:
   cur=accepted.copy();scale*=.42
   g,h=cache
  else:
   accepted=cur.copy();cache=g,h;best=value
  if it==steps:break
  if tie is not None:
   ng=np.zeros_like(g);nh=np.zeros_like(h)
   np.add.at(ng,tie,g);np.add.at(nh,tie,h)
   g=ng[tie];h=nh[tie]
  old=signed(cur)
  a=np.clip(old[N:]-scale*(g/h).clip(-4,4),-32,31)
  change=np.rint(a)-old[N:]
  gain=-(g*change+.5*h*change**2)
  head=5*max(0,14-k) if k else 75
  if head<75:gain[:,head:]=0
  col=np.argmax(gain,axis=1)
  proposal=cur.copy()
  proposal[N+row,col]=np.rint(a[row,col]).astype(int)%128
  if head==0:proposal=cur.copy()
  if k:
   t=old.copy();t[N:]=a
   ht=np.full_like(old,1.e-3);ht[N:]=h
   alt=project(cur,t,ht,k,m)
   # keep the mixed one-body/two-body bank frozen
   alt[:80]=cur[:80]
   if m==16:unit=(row+N)//16
   ch=(signed(alt)-old)[N:]
   gain2=-np.sum(g*ch+.5*h*ch**2,axis=1)
   better=np.bincount(unit,gain2)[unit]>np.bincount(unit,gain[row,col])[unit]
   proposal[N:][better]=alt[N:][better]
  if k:audit(proposal,k,m)
  if tie is not None:assert np.array_equal(proposal[N:],proposal[N+tie])
  cur=proposal
 return accepted,records
def refit(q,e,w,n=6):
 return cov(decode(q[N:],e).reshape(*w.shape[:2],N),w,w.shape[-1],n)
def obtain(r):
 path=Path(f'baseline{r}.npz')
 if path.exists():
  z=np.load(path);return tuple(z[key] for key in ('q','e','w','o'))
 q,e,w,o=table(r)
 original=metrics(Y(decode(q[N:],e).reshape(*w.shape[:2],N),w),w,o,decode(q[:N],e))
 before=[]
 if r==24:
  for _ in range(2):
   w=refit(q,e,w,10)
   q,hist=lift(q,e,w,0,30,7);before.append(hist)
  w=refit(q,e,w,8)
  m,o=summary(q,e,w)
 else:m=original
 log('base',shape=list(w.shape),original=original,unlocked=m,iterations=before,ranks=audit(q,0))
 np.savez(path,q=q,e=e,w=w,o=o)
 return q,e,w,o
def locked(r,k,m):
 dest=f'L12_{m}_{r}_{k}'
 if Path(dest+'.npz').exists():return
 q,e,w,o=obtain(r);b=w.shape[1];head=5*max(0,14-k)
 h=curvature(q,e,w,o)
 order=shuffle(q,h,b,head)
 w=w.reshape(-1,w.shape[-1])[order[N:]-N].reshape(w.shape)
 q=q[order];h=h[order]
 t,soft=softer(q,h,head,k==15)
 p=project(q,t,h,k,m)
 audit(p,k,m)
 w=refit(p,e,w,8)
 final,curve=lift(p,e,w,k,m,4)
 ranks=audit(final,k,m)
 w=refit(final,e,w,6)
 metrics1,o=summary(final,e,w)
 log('locks',artifact=dest,shape=list(w.shape),k=k,m=m,head=head,ranks=ranks,soft=soft,dc=curve,changed=int(np.sum(final!=q)),**metrics1)
 np.savez(dest,q=final,e=e,w=w,o=o,order=order)
if __name__=='__main__':
 for k in [15,2,4,6,8,10,12,3,5,7,9,11,13,14]:
  for r in [15,24]:locked(r,k,30)
 for k in [15,2,8]:
  for r in [15,24]:locked(r,k,16)

