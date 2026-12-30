# SPDX-License-Identifier: Apache-2.0
# Modified #92, math and symbolic replay excerpts. See NOTICE and adapt92.py.
# Copyright 2026 V2-APEX contributors, changes #82, #85, #92
from physics import *
from scipy.optimize import minimize
import bank_solver82 as bank
step=STEP
sc=SC
support=splitmass
def tensor(u,w):
    return (w.transpose(0,2,1)@proj(u).reshape(*w.shape[:2],-1)).reshape(-1,D)
def exact_refit(u,w,M,sweeps=2):
    """For each rho solve min ||R-P^T W W^T P||_F over rank <= C, PSD, exactly on span(P)."""
    r,b,c=w.shape;w=w.copy();us=u.reshape(r,b,N)
    K=(u@u.T)**2;K=K.reshape(r,b,r,b).transpose(0,2,1,3)
    P=(us[:,:,I]*us[:,:,J]*sc).copy(order='C')
    proj=(P.reshape(-1,len(I))@M).reshape(P.shape)@P.transpose(0,2,1)
    del P
    for _ in range(sweeps):
        for h in range(r):
            a,V=np.linalg.eigh(K[h,h]);live=a>max(a)*1.e-11
            B=V[:,live]/np.sqrt(a[live])
            cross=K[h]@w;cross[h]=0
            X=cross.transpose(1,0,2).reshape(b,-1)
            L=B.T@(proj[h]-X@X.T)@B
            d,Z=np.linalg.eigh(.5*(L+L.T))
            new=B@(Z[:,-c:]*np.sqrt(d[-c:].clip(0)))
            if new.shape[1]<c:new=np.pad(new,((0,0),(0,c-new.shape[1])))
            # Orthogonal alignment to the old copy frame, invariant to physical error.
            l,_,rt=np.linalg.svd(new.T@K[h,h]@w[h])
            w[h]=new@(l@rt)
    return w
class FixedGap:
    """Exact Gram contraction with the residual anchored in FP64."""
    def __init__(self,z,mat):
        self.w0=w=z["W"]
        self.o=z["H2_I"]-w.sum(1)
        self.r,self.b,c=w.shape
        self.u=z["U"].reshape(-1,N)
        p=self.u[:,I]*self.u[:,J]*SC
        y=(w.transpose(0,2,1)@p.reshape(self.r,self.b,-1)).reshape(-1,len(I))
        e=y.T@y-mat
        self.e02=np.vdot(e,e)
        self.k=(p@p.T).reshape(self.r,self.b,self.r,self.b).transpose(0,2,1,3).copy()
        p=p.reshape(self.r,self.b,-1)
        self.lin=(p@e)@p.transpose(0,2,1)
        self.g0=w@w.transpose(0,2,1)
        # Orthogonal right complement of the physical offsets.
class Coupled:
    def __init__(self,raw,z):
        self.raw=raw
        self.f=f=FixedGap(z,raw.M)
        self.w0=f.w0
        self.o=f.o
        self.r,self.b,self.c=self.w0.shape
        self.vs=proj(f.u)
        self.one=decode(z['angle_words'][:76],z['tree_edges'])
        self.p1=proj(self.one)
        self.grid=z['angle_words']
        self.ker=f.k[np.arange(self.r),np.arange(self.r)]
        self.K=self.w0.transpose(0,2,1)@self.ker@self.w0
        self.z=z
        self.x0=np.zeros(self.w0.size+self.o.size)
    def metric(self,alpha,damp):
        ev,L=np.linalg.eigh(self.ker)
        # Approximate smooth curvature of the eigenvalue reconstruction and W^T P.
        sp,R=np.linalg.eigh(self.K+alpha*self.o[:,:,None]*self.o[:,None,:])
        self.L=L
        self.R=R
        self.scale=1./np.sqrt(np.maximum(0,ev[:,:,None])*np.maximum(0,sp[:,None,:])+damp)
        g,V=np.linalg.eigh(self.K)
        self.O=V/np.sqrt(alpha*np.maximum(0,g[:,None,:])+.003)
    def decode(self,x):
        dx=x[:self.w0.size].reshape(self.w0.shape)
        raww=self.w0+self.L@(dx*self.scale)@self.R.transpose(0,2,1)
        o=self.o+(self.O@x[self.w0.size:].reshape(self.r,self.c,1))[:,:,0]
        return raww,o
    def evaluate(self,x,weight=4.,cut=.01950,eta=1.e-6,eps=1.e-5,output=False):
        f=self.f
        raww,o=self.decode(x)
        v=(raww@o[:,:,None])[:,:,0]
        base=self.raw.base-unpack(v.ravel()@self.vs)
        e,ev,U,vals,perm=matched(base,self.one)
        err1=np.linalg.norm(e)
        adj=np.empty_like(ev)
        adj[perm]=self.p1@pack(e)
        sign=np.sign(ev)
        rem=AIM-self.raw.g0-abs(ev).sum()+ev.sum()
        if rem<10:return 1.e20,np.zeros_like(x)
        sq=(o*o).sum(axis=1,keepdims=True)
        a=o/sq
        rho=np.sqrt(.5*sq.sum()/rem)
        wh=raww+(rho-1.)*v[:,:,None]*a[:,None,:]
        oh=o/rho
        delta=wh@wh.transpose(0,2,1)-f.g0
        cov=(f.k@delta[None]@f.k.transpose(0,1,3,2)).sum(1)
        e2sq=f.e02+np.sum((2*f.lin+cov)*delta)
        gw=(f.lin+cov)@wh
        if output:return wh,oh,dict(e1=err1*1000,e2=np.sqrt(e2sq)*1000,rho=rho,
                          lam=np.sqrt(AIM*(2*(np.abs(ev).sum()+dm.lambda_h2(wh,oh))-AIM)))
        absw=np.hypot(wh,eps)
        b=wh.sum(1)+oh
        ab=np.hypot(b,eps)
        m=absw.sum(1)+ab
        gh=.5*eta*m*b/ab
        gw+=.5*eta*m[:,None,:]*(wh/absw)+gh[:,None,:]
        lam_smooth=np.abs(ev).sum()+.25*np.sum(m*m)
        excess=max(0.,err1-cut)
        price=.25*e2sq+.5*weight*excess**2+eta*(lam_smooth-283.)
        ga=(gw.transpose(0,2,1)@v[:,:,None])[:,:,0]
        drho=np.sum(ga*a)-np.sum(gh*o)/rho**2
        w1=weight*excess/max(err1,1.e-14)
        # d rho / d g_spectral = rho/(2 rem). d g_spectral / d v = -P(sign-1).
        eig=-w1*adj-eta*sign-drho*rho/(2*rem)*(sign-1.)
        dv=(self.vs@pack(w1*e+(U*eig)@U.T)).reshape(v.shape)
        dv+=(rho-1.)*(gw@a[:,:,None])[:,:,0]
        go=gh/rho+drho*rho*o/sq.sum()+(raww.transpose(0,2,1)@dv[:,:,None])[:,:,0]
        go+=(rho-1.)*(ga-2.*a*(o*ga).sum(1,keepdims=True))/sq
        gw+=dv[:,:,None]*o[:,None,:]
        gx=(self.L.transpose(0,2,1)@gw@self.R)*self.scale
        gz=self.O.transpose(0,2,1)@go[:,:,None]
        return float(price*1.e6),np.concatenate((gx.ravel(),gz.ravel()))*1.e6
def free_one(h,q,e,stop,rounds=10):
    """Polish the free prefix only. The entire locked suffix stays bit-identical.
    Recompute the exact branch of the eigenvalue matching after each sweep.
    """
    if stop==0:return q,0
    q=q.copy()
    a=np.arange(stop);turn=np.repeat([-1,1,-2,2,-4,4],stop)
    col=np.tile(a,6);cs=np.cos(turn[:,None]*step)-1;sn=np.sin(turn[:,None]*step)
    sub=support(e);rng=np.random.default_rng(411)
    changes=0
    for _ in range(rounds):
        v=decode(q,e)
        err,_,_,vals,perm=matched(h,v)
        jac=np.zeros((N,stop,N));amp=np.zeros((N,N));amp[:,0]=1.
        c=np.cos(step*q);s=np.sin(step*q)
        for k,(i,j) in enumerate(e):
            jac[:,:,j]=jac[:,:,i]*s[:,k,None];jac[:,:,i]*=c[:,k,None]
            if k<stop:
                jac[:,k,i]=-s[:,k]*amp[:,i];jac[:,k,j]=c[:,k]*amp[:,i]
            amp[:,j]=s[:,k]*amp[:,i];amp[:,i]*=c[:,k]
        old=q.copy();before=(err**2).sum()
        for i in rng.permutation(N):
            d=cs*sub[col]*v[i]+sn*jac[i,col]
            t=vals[i]*(err-vals[i]*np.outer(v[i],v[i]))
            delta=2*(2*d@(t@v[i])+np.sum((d@t)*d,axis=1))
            new=bank.signed(q[i,col])+turn
            delta[(new< -32)|(new>31)]=np.inf
            k=delta.argmin()
            if delta[k]>=-1e-14:continue
            u=v[i]+d[k]
            err+=vals[i]*(np.outer(u,u)-np.outer(v[i],v[i]))
            q[i,col[k]]=(int(q[i,col[k]])+int(turn[k]))%128
        if np.array_equal(old,q):break
        er=matched(h,decode(q,e))[0]
        if (er**2).sum()>=before:q=old;break
        changes+=int((old!=q).sum())

    return q,changes
def accept(q,loc,turns,u,w,tree,y,M,rows,e,U,perm,z,alpha):
    n=len(loc)
    if not n:return q,0,0.
    ans=q.copy(); d=proj(decode(turns,tree))-proj(u[loc])
    C=np.zeros((n,len(w),w.shape[2]))
    C[np.arange(n),loc//w.shape[1]]=w.reshape(-1,w.shape[2])[loc]
    C=C.reshape(n,-1)
    a=C@y;cc=C@C.T;aa=a@a.T;ad=a@d.T;dd=d@d.T
    rd=y.T@(y@d.T)-M@d.T;dr=d@rd
    lin=np.einsum("ij,ji->i",a,rd);mu=cc.diagonal();norm=dd.diagonal()
    de=z[loc,None]*(d-(d@proj(U.T[perm]).T)@proj(rows))
    rho=de@de.T
    extra=alpha*(2*(de@pack(e))+rho.diagonal())
    active=np.ones(n,bool);total=0.
    while np.any(active):
        r=ad.diagonal();f=4*lin+2*mu*dr.diagonal()+2*aa.diagonal()*norm+2*r*r+4*mu*r*norm+mu**2*norm**2+extra
        f[~active]=np.inf;j=f.argmin()
        if f[j]>=-1.e-16:break
        total+=f[j];active[j]=False
        ans[loc[j]]=turns[j]
        b=dd[j];s=ad[j].copy();t=ad[:,j].copy();cross=cc[:,j]
        lin+=aa[:,j]*b+t*(s+mu[j]*b)
        dr+=np.outer(s,b)+np.outer(b,s+mu[j]*b)
        lin+=cross*dr[j]
        aa+=np.outer(t,cross)+np.outer(cross,t+norm[j]*cross)
        ad+=np.outer(cross,b)
        extra+=2*alpha*rho[j]
    return ans,int((~active).sum()),float(total)
def propose(x,q,w,o,start,P,alpha,anchor=False,limit=220):
    u=decode(q,x.e);v=u[N:];r,b,c=w.shape
    y=tensor(v,w)
    h=x.base-unpack(o.ravel()@y)
    e,ev,U,vals,perm=matched(h,u[:N])
    adj=np.empty_like(ev);adj[perm]=proj(u[:N])@pack(e)
    gy=pack(e-(U*adj)@U.T)
    z=(w@o[:,:,None]).reshape(-1)
    H=bank.curvature(q,x.e,w,vals)[N:]
    # Projector adjoint of the two residuals. Use Y(Y^T Y-M), never N^4.
    tmp=(y@y.T)@y-y@x.M
    grad=(4*(w@tmp.reshape(r,c,-1))).reshape(-1,len(I))
    grad+=2*alpha*z[:,None]*gy
    gu=np.empty_like(v)
    for i in range(0,len(v),96):
        sl=slice(i,i+96)
        gu[sl]=2*(unpack(grad[sl])@v[sl,:,None])[:,:,0]
    del tmp,grad
    a=np.zeros_like(v);a[:,0]=1.
    amp=np.empty_like(q[N:],dtype=float);g=np.empty_like(amp)
    co=np.cos(step*q[N:]);si=np.sin(step*q[N:])
    for k,(i,j) in enumerate(x.e):
        amp[:,k]=a[:,i];a[:,j]=si[:,k]*amp[:,k];a[:,i]*=co[:,k]
    for k in range(74,-1,-1):
        i,j=x.e[k]
        g[:,k]=step*amp[:,k]*(co[:,k]*gu[:,j]-si[:,k]*gu[:,i])
        gu[:,i]=co[:,k]*gu[:,i]+si[:,k]*gu[:,j]
    H+=2*alpha*step**2*(z[:,None]*amp)**2
    H=np.maximum(H,1.e-23)
    initial=bank.signed(q[N:]);target=(initial-(g/(2.14*H)).clip(-3,3)).clip(-32,31)
    # Choose the best individual prefix edit, or one complete legal suffix.
    cur=q[N:].copy()
    new=np.rint(target).astype(int);d=new-initial
    gain=-d*(g+H*d);head=start*5
    k=gain[:,:head].argmax(1);a=np.arange(len(cur))
    head_gain=gain[a,k]
    alt=cur.copy()
    alt[a,k]=((cur[a,k].astype(int)+d[a,k])%128).astype('u1')

    # Minimize over a free common XOR per lane. This leaves every locked
    # low-mode and output constraint unchanged, even for long chains.
    other=common_words(cur,target,H,head)
    d=bank.signed(other)-initial[:,head:]
    sg=(-d*(g[:,head:]+H[:,head:]*d)).sum(1)
    if anchor:sg.fill(-np.inf)
    use=sg>head_gain
    alt[use]=cur[use];alt[use,head:]=other[use]
    gain=np.maximum(sg,head_gain)
    loc=np.argsort(-gain)[:limit];loc=loc[gain[loc]>1.e-17]

    trial=q.copy()
    trial[N:],count,_=accept(cur,loc,alt[loc],v,w,x.e,y,x.M,u[:N],e,U,perm,z,alpha)
    return trial,len(loc),count

def common_words(cur,target,H,head):
    total=np.zeros((len(cur),5,64))
    for j in range(head,75,5):
        sl=slice(j,j+5)
        cost=bank.angle_costs(target[:,sl],H[:,sl])
        total+=np.take_along_axis(cost,(cur[:,sl,None]&63)^np.arange(64),axis=2)
    shift=total.argmin(2)
    return np.hstack([bank.physical((cur[:,j:j+5]&63)^shift,cur[:,j:j+5]) for j in range(head,75,5)])
def polish_one_shared(x,q,w,o,start):
    h=x.base-unpack(o.ravel()@tensor(decode(q[N:],x.e),w))
    head=start*5
    q=q.copy()
    rows=decode(q[:N],x.e)
    err,ev,U,vals,perm=matched(h,rows)
    g=4*vals[:,None]*(rows@err);a=np.zeros_like(rows);a[:,0]=1.
    amp=np.empty((N,75));grad=np.empty_like(amp)
    c=np.cos(step*q[:N]);s=np.sin(step*q[:N])
    for k,(i,j) in enumerate(x.e):
        amp[:,k]=a[:,i];a[:,j]=s[:,k]*amp[:,k];a[:,i]*=c[:,k]
    for k in range(74,-1,-1):
        i,j=x.e[k]
        grad[:,k]=step*amp[:,k]*(c[:,k]*g[:,j]-s[:,k]*g[:,i])
        g[:,i]=c[:,k]*g[:,i]+s[:,k]*g[:,j]
    H=2*(vals[:,None]*amp*step)**2
    target=(bank.signed(q[:N])-grad/np.maximum(2.06*H,1e-14)).clip(-32,31)
    t=q[:N].copy();t[:,head:]=common_words(t,target,H,head)
    v=decode(t,x.e);best=(err**2).sum()
    for i in np.flatnonzero((t!=q[:N]).any(1)):
        old=rows[i].copy();rows[i]=v[i]
        _,ix=linear_sum_assignment(-np.abs(rows@U))
        val=np.sum(((rows.T*ev[ix])@rows-h)**2)
        if val<best:best=val;q[i]=t[i]
        else:rows[i]=old
    q[:N],_=free_one(h,q[:N],x.e,head,3)
    return q

