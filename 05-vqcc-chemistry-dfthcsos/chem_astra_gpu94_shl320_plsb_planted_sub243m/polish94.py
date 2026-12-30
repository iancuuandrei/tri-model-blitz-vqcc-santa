# SPDX-License-Identifier: Apache-2.0
# Bounded chart, softened offsets. Adapted #94 from #83, #92 and #93 for dynamic mixed-bank one-body locks and local pairs.
from working_set import limit_rss,peak_rss
limit_rss(1040)
from weights94 import *
from locks94 import Lock,chart,rref
from orientation import planted_shift
from receipt92 import cpu_info
def signed(q):return ((np.asarray(q,dtype=int)+32)%64)-32
def curvature(q,edges,W,one_values):
    """Exact squared Frobenius Jacobian norms per bin of the shifted tensors.
    one_values are matched ideal eigenvalues, in submitted row order.
    The two-body rows target error_2, one-body rows target error_1.
    This is Gauss-Newton curvature, not the residual-dependent full Hessian.
    """
    w=np.asarray(W,float);q=np.asarray(q,float);r,b,c=w.shape
    n=q.shape[1]+1;edges=np.asarray(edges,int)
    if q.shape!=(n+r*b,n-1) or edges.shape!=(n-1,2) or np.shape(one_values)!=(n,):raise ValueError('shape')
    co=np.cos(q*(np.pi/64));si=np.sin(q*(np.pi/64))
    u=np.zeros((len(q),n));u[:,0]=1.;amp=np.empty_like(q)
    for k,(i,j) in enumerate(edges):
        amp[:,k]=u[:,i];u[:,j]=amp[:,k]*si[:,k];u[:,i]=amp[:,k]*co[:,k]
    H=np.empty_like(q);H[:n]=2*(np.asarray(one_values)[:,None]*amp[:n])**2
    v=u[n:].reshape(r,b,n)
    # B_i=sum_c w_ic X_c, represented via the projector Gram.
    K=v@v.transpose(0,2,1);a=w@w.transpose(0,2,1)
    mass=np.einsum('rij,rij->ri',a@(K**2),a).ravel()
    z=((a*K)@v).reshape(-1,n)
    for k in range(n-2,-1,-1):
        i,j=edges[k]
        jac=co[n:,k]*z[:,j]-si[n:,k]*z[:,i]
        H[n:,k]=(4*mass+8*jac**2)*amp[n:,k]**2
        z[:,i]=co[n:,k]*z[:,i]+si[n:,k]*z[:,j]
    return np.maximum(H,0)*(np.pi/64)**2



def one_grid(h,edges,lock,share=.068,inner=36):
    """Lock one-body eigenvectors in a scaled FP64 angular chart."""
    ev,v=np.linalg.eigh(h)
    order=np.argsort(-abs(ev)); slots=np.argsort(np.arange(N)%16,kind="stable");r=np.empty(N,int);r[slots]=order;th=chart(angles(v.T[r],edges),edges,0)[0]
    mask=np.zeros_like(th,dtype=bool)
    occ=np.zeros(N,dtype=int)
    lev=[]
    for a,b in edges:
        lev.append(int(occ[a]))
        occ[b]=occ[a]=occ[a]+1
    levels=[(k,edges[k,0],edges[k,1]) for k in
            (np.flatnonzero(np.asarray(lev)==d) for d in range(max(lev)+1))]
    def forward(x):
        c,s=np.cos(x),np.sin(x)
        u=np.zeros((N,N))
        u[:,0]=1.
        amp=np.empty_like(th)
        for k,a,b in levels:
            z=u[:,a]
            amp[:,k]=z
            u[:,a],u[:,b]=z*c[:,k],z*s[:,k]
        return u,amp,c,s
    center=(planted_shift(76).astype(float)-.5)*STEP
    def objective(z):
        x=th+scale*z.reshape(th.shape)
        u,amp,c,s=forward(x)
        i,j=linear_sum_assignment(-np.abs(u@v))
        vals=np.empty_like(ev)
        vals[i]=ev[j]
        err=(u.T*vals)@u-h
        grad=2.*vals[:,None]*(u@err)
        g=np.empty_like(th)
        for k,a,b in reversed(levels):
            l,r=grad[:,a],grad[:,b]
            g[:,k]=amp[:,k]*(c[:,k]*r-s[:,k]*l)
            grad[:,a]=c[:,k]*l+s[:,k]*r
        wall=(x-center)-np.clip(x-center,-31.5*STEP,31.5*STEP)
        st=.7*np.maximum(0.,stiff)**2
        return .5*(np.vdot(err,err)+(st*wall**2).sum()),((g+st*wall)*scale).ravel()
    while not mask.all():
        u,amp,_,_=forward(th)
        _,_,_,vals,_=matched(h,u)
        stiff=np.abs(vals[:,None]*amp)
        count=min((~mask).sum(),max(14,int((~mask).sum()*share)))
        stiff[mask]=-1.
        ids=np.argpartition(-stiff.ravel(),count-1)[:count]
        mask.ravel()[ids]=True
        for idx in ids[np.argsort(-stiff.ravel()[ids])]: i,j=divmod(int(idx),75);th[i,j]=lock.add(i,j,th[i,j]/STEP)*STEP
        if not mask.all():
            scale=np.where(mask,0.,1./np.maximum(1.e-4,stiff))
            result=minimize(objective,np.zeros(th.size),jac=True,method="L-BFGS-B",
                            options=dict(maxiter=inner,ftol=1.e-14,gtol=1.e-8,maxcor=13))
            th+=scale*result.x.reshape(th.shape)
    return words(th)

def store(x,q,w,o,dest):
    np.savez(dest,brot=np.int64(7),angle_words=q,tree_edges=x.e.astype('<i8'),
        U=decode(q[N:],x.e).reshape(*w.shape[:2],N),W=w,H2_I=o+w.sum(1),
        H1_I=x.fixed['H1_I'],Hsym_lower=x.fixed['Hsym_lower'])
def fit(x,q,w,o,num,alpha,eta,cut):
    z=dict(U=decode(q[N:],x.e),W=w,H2_I=o+w.sum(1),tree_edges=x.e,angle_words=q)
    model=Coupled(x,z)
    model.metric(alpha,.0004)
    def fg(t):return model.evaluate(t,alpha,cut,eta,8.e-6)
    sol=minimize(fg,model.x0,jac=True,method='L-BFGS-B',options=dict(maxiter=num,maxls=24,maxcor=14,ftol=1.e-14,gtol=1.e-9))
    w,o,_=model.evaluate(sol.x,output=True)
    wt,ot=rotate(w,o,iters=100)
    return wt,ot,dict(iterations=sol.nit,evals=sol.nfev,stop=str(sol.message),alpha=alpha,eta=eta,cut=cut)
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
    H=curvature(q,x.e,w,vals)[N:]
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
    initial=signed(q[N:]);target=(initial-(g/(2.14*H)).clip(-3,3)).clip(-32,31)

    # Jointly enumerate each low-bit coset and re-round the high bits with carry.
    # Combine two beneficial disjoint edits per orbital before exact acceptance.
    choices=np.empty_like(initial)
    scores=np.zeros((len(initial),15))
    for k in range(15):
        sl=slice(5*k,5*k+5)
        low=initial[:,sl]; t=target[:,sl]
        width=max(P.widths[k:k+2])
        if not width:
            best=np.rint(t).astype(int)
        else:
            codes=kernel(P,width)
            b=(low[:,None,:]&7)^codes[None,:,:]
            vals=(b+8*np.rint((t[:,None,:]-b)/8).clip(-4,3)).astype(int)
            dis=vals-low[:,None,:]
            cost=(dis*(g[:,None,sl]+H[:,None,sl]*dis)).sum(2)
            best=vals[np.arange(len(low)),cost.argmin(1)]
        choices[:,sl]=best
        d=best-low;scores[:,k]=-(d*(g[:,sl]+H[:,sl]*d)).sum(1)
    take=np.argsort(-scores,axis=1)[:,:start]
    hit=np.zeros_like(scores,dtype=bool);hit[np.arange(len(initial))[:,None],take]=True
    hit&=scores>0
    move=np.where(np.repeat(hit,5,axis=1),choices-initial,0)
    alt=((q[N:].astype(int)+move)%128).astype('u1')
    gain=(scores*hit).sum(1)
    loc=np.argsort(-gain)[:limit];loc=loc[gain[loc]>1.e-17]
    trial=q.copy()
    trial[N:],count,_=accept(q[N:],loc,alt[loc],v,w,x.e,y,x.M,u[:N],e,U,perm,z,alpha)
    return trial,len(loc),count
def kernel(lock,r):
    rows=dict(rref(lock.checks[:r]))
    free=[j for j in range(30) if j%6<3 and j not in rows]
    assert len(free)==15-r
    code=[]
    for i in range(1<<len(free)):
        p=sum((i>>b&1)<<j for b,j in enumerate(free))
        for j,t in rows.items():p|=((t&p).bit_count()&1)<<j
        code.append([(p>>(6*l))&7 for l in range(5)])
    return np.array(code)
def left_prefix(q,x,w,o,head):
    if head>0:
        h=x.base-unpack(o.ravel()@tensor(decode(q[N:],x.e),w))
        q[:N],_=free_one(h,q[:N],x.e,head,14)
    return q
def recover(name,deep=0):
    t0=clock()
    folder=HERE/'runs'/name
    m=json.loads((folder/'report.json').read_text())
    assert m['grid_sha256']==digest(folder/'grid.npz')
    z=dict(np.load(folder/'grid.npz'))
    x=Raw();x.dual();x.e=z['e']
    w=z['w'];q2=z['q']
    head=(14-m['nf'])*5
    lock=Lock(m['widths'],m['plant'],m['seed'])
    lock.check(q2,76)
    # Address 76..79 is immutable and fixes the mixed-bank obligations for 64..75.
    lock.fill(q2[:4],76)
    y=tensor(decode(q2,x.e),w)
    o=soften(x,y,x.offsets(y,w)[0],.145); w,o=gap_retract(x,y,w,o); w,o=rotate(w,o,iters=180)
    h=x.base-unpack(o.ravel()@tensor(decode(q2,x.e),w))
    q1=one_grid(h,x.e,lock)
    q=np.vstack((q1,q2));lock.check(q)
    print(name,'one-body complete',round(clock()-t0,1),flush=True)
    stats=[]
    paths=[]
    def checkpoint(stage):
        f=folder/(stage+'.npz'); lock.check(q)
        store(x,q,w,o,f)
        paths.append(str(f))
        print(name,stage,round(clock()-t0,1),peak_rss(),flush=True)
    checkpoint('initial')
    y=tensor(decode(q2,x.e),w)
    q=left_prefix(q,x,w,o,head)
    rows=decode(q[:N],x.e)
    o=absorb_one(x,y,w,o,rows,cut=.01925)
    o=active_offsets(x,y,w,o,rows,cut=.01935)
    w,o=gap_retract(x,y,w,o)
    for it,(num,alpha,eta,rounds) in enumerate([(94,.10,1.3e-6,9),(130,.48,1.65e-6,0)]+([(164,.09,1.15e-6,18),(198,.57,1.75e-6,0)] if deep else [])):
        q=left_prefix(q,x,w,o,head)
        w,o,rec=fit(x,q,w,o,num,alpha,eta,.01934 if rounds else .01955)
        accepted=0
        for j in range(rounds):
            q,attempts,n=propose(x,q,w,o,1+j%2,lock,.055,limit=178)
            lock.check(q);accepted+=n
            if n==0 and j>=3:break
        rec.update(accepted=accepted,rounds=rounds)
        stats.append(rec)
        if not rounds:
            q=left_prefix(q,x,w,o,head)
            w,o=rotate(w,o,iters=360)
            checkpoint('table' if it==1 else 'deep')
    savejson(folder/'recovery.json',dict(fit=stats,grid=m['grid_sha256'],seconds=clock()-t0,process=cpu_info()))
    return paths
if __name__=='__main__':
    paths=recover(sys.argv[1],int(sys.argv[2]) if len(sys.argv)>2 else 0)
    subprocess.run([sys.executable,'-B','-u','receipt92.py',*paths],check=True)

