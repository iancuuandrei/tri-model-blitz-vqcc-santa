# SPDX-License-Identifier: Apache-2.0
"""On-device #98 derivatives, chained tag elimination and row Gram products."""
from accel144 import t,kernel,tensor
import bank98 as bk,project96 as pj,polish96 as pol,joint96 as jo,grouped as gr,one96 as one
import bank_solver82 as bank
from physics import I,J,SC,decode,pack,unpack,matched,proj,STEP,chart_gradient
from codes import lookup,parity
import numpy as np,sys,functools,ctypes as ct
def d(a):return t.as_tensor(a,device='cuda')
def cpu(x):return x.cpu().numpy()
@functools.lru_cache(None)
def coord():return d(I),d(J),d(SC)
def project(u):
 i,j,s=coord()
 return u[:,i]*u[:,j]*s
def gradient(raw,q,w,tree):
 r,b,c=w.shape
 u=decode(q,tree);v=d(u)
 W=d(w)
 y=(W.transpose(1,2)@project(v).reshape(r,b,-1)).reshape(r*c,-1)
 e=y.T@y-raw.gtarget
 grad=(W@(y@e).reshape(r,c,-1)).reshape(len(u),-1)
 mass=(W@y.reshape(r,c,-1)).square().sum(2).reshape(-1,1)
 i,j,s=coord()
 G=t.empty((len(u),76,76),device='cuda',dtype=t.float64)
 grad/=s
 G[:,i,j]=grad;G[:,j,i]=grad
 g,amp=chart_gradient(q,tree,cpu(2*(G@v[:,:,None])[:,:,0]))
 return u,y,e,g/STEP,cpu(mass)*amp**2
def row_gram(q,loc,turns,u,w,tree,y,res,info=None):
 n=len(loc)
 if not n:return q,0,0.
 ans=q.copy(); delta=project(d(decode(turns,tree)))-project(d(u[loc]))
 C=np.zeros((n,len(w),w.shape[2]))
 C[np.arange(n),loc//w.shape[1]]=w.reshape(-1,w.shape[2])[loc]
 C=d(C.reshape(n,-1))
 a=C@y;cc=C@C.T;aa=a@a.T;ad=a@delta.T;dd=delta@delta.T
 rd=res@delta.T;dr=delta@rd
 lin=(a*rd.T).sum(1)
 if info is not None:
    rows,e,U,perm,z,alpha=info
    de=d(z[loc,None])*(delta-(delta@d(proj(U.T[perm])).T)@d(proj(rows)))
    rho=de@de.T
    extra=cpu(alpha*(2*(de@d(pack(e)))+rho.diagonal()))
    rho=cpu(rho)
 else:extra=np.zeros(n)
 gram=cpu(t.stack([aa,cc,ad,dd,dr]).contiguous())
 lin=cpu(lin.contiguous())
 if info is None:rho=None;alpha=0.
 take=np.zeros(n,'u1')
 assert n<=260 and gram.flags.c_contiguous and extra.flags.c_contiguous and (rho is None or rho.flags.c_contiguous)
 total=native()(n,gram.ctypes.data,lin.ctypes.data,extra.ctypes.data,None if rho is None else rho.ctypes.data,alpha,take.ctypes.data)
 mask=take.astype(bool)
 ans[loc[mask]]=turns[mask]
 return ans,int(take.sum()),total
@functools.lru_cache(None)
def native():
 f=ct.CDLL(str(pj.HERE/'greedy144.dll')).greedy144
 f.restype=ct.c_double;f.argtypes=[ct.c_int]+[ct.c_void_p]*4+[ct.c_double,ct.c_void_p]
 return f
def step(raw,q,w,o,spec,alpha,j):
 u,y,res,g,h=gradient(raw,q[76:],w,raw.e)
 rows=decode(q[:76],raw.e);H=raw.base-unpack(cpu(d(o.ravel())@y))
 e,ev,U,vals,perm=matched(H,rows)
 adj=np.empty_like(ev);adj[perm]=proj(rows)@pack(e)
 z=(w@o[:,:,None]).reshape(-1)
 extra=alpha*z[:,None]*(u@(e-(U*adj)@U.T))
 add,amp=chart_gradient(q[76:],raw.e,extra)
 g+=add/STEP;h+=.5*alpha*(amp*z[:,None])**2
 trial,gain,groups=pol.proposal(q[76:],g,h,spec,76,1.003,j%4==3)
 idx,alt=gr.bestblock(q[76:],trial,gain,groups,190)
 new,n,delta=row_gram(q[76:],idx,alt,u,w,raw.e,y,res,(rows,e,U,perm,z,alpha))
 q[76:]=new
 pj.verify_partition(q,spec)
 pj.info('joint',j,n,delta*1e6,np.linalg.norm(e)*1000,float(res.norm())*1000)
 return n
def two(raw,q,w,spec,steps):
 q=q.copy()
 prev=None
 for j in range(steps):
    u,y,e,g,h=gradient(raw,q[76:],w,raw.e)
    norm=e.square().sum().item()
    if prev is not None:assert abs(prev-norm)<1e-10
    cond=j%3==2 or (j>1 and j%2==1 and any(z['mode'] in (16,18) for z in spec))
    trial,gain,groups=pol.proposal(q[76:],g,h,spec,76,1.008 if j<6 else 1.0001,cond)
    idx,alt=gr.bestblock(q[76:],trial,gain,groups,260)
    q[76:],changes,delta=row_gram(q[76:],idx,alt,u,w,raw.e,y,e)
    prev=norm+delta
    del u,y,e
    if j==0 or j%3==2 or j+1==steps:pj.info('two',j,changes,1000*np.sqrt(prev))
    if not cond and (changes==0 or delta>-1.e-11):break
 pj.verify_partition(q,spec)
 return q
oldreg=pj.project_regular
def regular(x,g,h,ch,T,floor=.02):
 k=30-ch['mode'];P=np.array(ch['P'],'u2')
 n=len(x);m=T.shape[1]
 if m==1 or k>12 or n<100:return oldreg(x,g,h,ch,T,floor)
 ar=t.arange(n,device='cuda'); idx=t.arange(1<<k,device='cuda')
 bills=t.zeros((n,1<<k),dtype=t.float64,device='cuda');tags=tensor(T,'i8')
 stack=[]
 for j in range(m):
    kj=ch.get('first_k',k) if j==0 else k
    mask=(1<<kj)-1
    s=slice(5*j,5*j+5)
    delta=bank.signed(np.arange(64))-bank.signed(x[:,s])[...,None]
    base=h[:,s,None]*delta*delta
    cost=base+g[:,s,None]*delta
    if floor>=0:cost=np.maximum(cost,base*floor)
    lut=tensor(lookup(P&mask),'i4');values=d(cost)
    price=t.empty((n,1<<kj),dtype=t.float64,device='cuda')
    word=t.empty((n,5,1<<kj),dtype=t.int32,device='cuda')
    kernel()[0](n,1,(1<<kj)*16,values,lut,price,word,1<<kj)
    bills+=price.gather(1,(tags[:,j,None]^idx)&mask)
    stack.append((mask,lut,word))
 anchor=bills.argmin(1)
 out=[]
 for j,(mask,lut,word) in enumerate(stack):
    synd=(anchor^tags[:,j])&mask
    cols=[]
    for i in range(4,-1,-1):
        col=word[ar,i,synd].long();cols.append(col)
        synd=synd^lut[i,col]
    out.extend(cols[::-1])
 z=cpu(t.stack(out,dim=1))
 return (z^((z&32)<<1)).astype('u1')
def install():
 import jointfit96,relax98,regrow98,surface96
 for mod in (pj,pol,one,bk,jo,jointfit96,relax98,regrow98,surface96):
    mod.project_regular=regular;mod.two=two;mod.step_joint=step

