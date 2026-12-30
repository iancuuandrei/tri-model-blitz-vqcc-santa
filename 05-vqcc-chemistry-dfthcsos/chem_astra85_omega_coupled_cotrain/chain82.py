# SPDX-License-Identifier: Apache-2.0
"""Adjacent locks, including optimization of the free preceding endpoint.
For each bank choose one syndrome per node up to a shared per-row shift.
"""
from experiment82 import *
from recover82 import Coupled,minimize
from synth import high_label
def weighted(x,alpha):
    # Include the perturbation of H1 from a changed projector at fixed offsets.
    H=x.H.copy()
    coeff=(x.w@x.o[:,:,None]).reshape(-1)
    H[N:]+=alpha*2*step**2*(coeff[:,None]**2)*((x.u[N:]**2)@support(x.e).T)
    return H
def endpoint_order(x,P,H):
    # The final two nodes share no tree vertices. Their payloads are invariant
    # under replanting M16, so all 127 destinations in each rho are legal.
    tabs=[]
    for k in (13,14):
        sl=slice(5*k,5*k+5)
        tabs.append(bank.prices(bank.angle_costs(bank.signed(x.q[:,sl]),H[:,sl]),P,False)[0])
    S=tabs[0].shape[1]
    d=np.empty((A,S),'f8')
    for s in range(S):d[:,s]=np.min(tabs[0]+tabs[1][:,np.arange(S)^s],axis=1)
    order=np.arange(A);bill=[]
    for _ in range(10):
        labels=np.array([d[order[i:i+16]].sum(0).argmin() for i in range(0,A,16)])
        bill.append(float(d[order,np.repeat(labels,16)[:A]].sum()))
        nxt=assign_tags(d,np.repeat(labels,16)[:A])
        if np.array_equal(nxt,order):break
        order=nxt
    return order,labels,bill

def chain(x,n,P,H,order,prior,passes=4):
    start=14-n;depth=n+1
    q=plant(x.q[order],x.e,GA)
    assert np.array_equal(np.sort(order),np.arange(A))
    assert np.all(order[:N]<N) and np.all((order[N:]-N)//127==np.arange(A-N)//127)
    w=x.w.reshape(A-N,-1)[order[N:]-N].reshape(x.w.shape)
    h=H[order]
    price=[];code=[]
    for k in range(start,15):
        sl=slice(k*5,k*5+5)
        a,b=bank.prices(bank.angle_costs(bank.signed(q[:,sl]),h[:,sl]),P)
        price.append(a);code.append(b)
    price=np.stack(price)
    labels=np.zeros(((A+15)//16,depth),'u2')
    labels[:,-prior.shape[1]:]=prior
    lab,u,bill=bank.joint(price,labels,passes)
    for k in range(depth):
        s=u^lab[np.arange(A)//16,k]
        sl=slice((start+k)*5,(start+k+1)*5)
        q[:,sl]=bank.physical(bank.unpack5(code[k][np.arange(A),s]),q[:,sl])
        assert np.array_equal(bank.syndrome(q[:,sl],P),s)
        if k:
            d=q[:,sl]^q[:,sl.start-5:sl.start]
            bank.materialize(bank.pack5(d),P,15)
            assert modes(q[:,sl],q[:,sl.start-5:sl.start])==(len(P),15)
    assert np.array_equal(plant(plant(q,x.e,GA*0),x.e,GA),q)
    return q,w,lab,bill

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
    assert np.array_equal((q>>6)^((q>>5)&1),GA[:N,np.arange(75)%5])
    return q,changes

def stable(x,q,w,o,stop,its=105,alpha=.065,frac=.015,eta=2.2e-6,rounds=12,psd=True):
    """Exact block PSD proposal with damping and joint W, offset, free angle recovery."""
    q=q.copy()
    u=decode(q[N:],x.e)
    psdw=exact_refit(u,w,x.M,5) if psd else w
    wf=w+frac*(psdw-w)
    z=dict(U=u,W=wf,H2_I=o+wf.sum(1),tree_edges=x.e,angle_words=q)
    model=Coupled(x,z);model.metric(alpha,.0004)
    start=model.x0
    fun=lambda v:model.evaluate(v,alpha,.01935,eta,8.e-6)
    opt=minimize(fun,start,jac=True,method='L-BFGS-B',options=dict(maxiter=its,maxls=15,maxcor=14,ftol=1.e-13,gtol=1.e-9))
    w1,o1,_=model.evaluate(opt.x,output=True)
    wt,ot=rotate(w1,o1,iters=100)
    h=x.base-unpack(ot.ravel()@tensor(u,wt))
    q[:N],count=free_one(h,q[:N],x.e,stop,rounds)
    return q,wt,ot,dict(iterations=opt.nit,evaluations=opt.nfev,stop=str(opt.message),sweeps=5 if psd else 0,
            frac=frac,eta=eta,alpha=alpha,one_edits=count,free_cols=stop,psd_shift=np.linalg.norm(psdw-w))

def main(spec,nlist,prefix='m'):
    x=inputs();m=24;P=bank.output_basis(m,82);H=weighted(x,spec)
    order,labels,bill=endpoint_order(x,P,H)
    labels=labels[:,None]
    for n in nlist:
        name=f'{prefix}_{m}_15_{n:02d}'
        t=time.time();q,w,labels,v=chain(x,n,P,H,order,labels)
        print(name,'project',time.time()-t,v[:76].sum(),v[76:].sum(),flush=True)
        path='tables/'+name+'.npz'
        q,w,o,info=stable(x,q,w,x.o,5*(14-n))
        print(name,time.time()-t,info,flush=True)
        store_table(path,q,x.e,w,o)
        save('results/'+name+'.json',dict(m=m,L=15,followers=n,order=order.tolist(),P=P.tolist(),
             labels=labels.tolist(),pair_bills=bill,one_penalty=v[:N].sum(),two_penalty=v[N:].sum(),
             fit=info,alpha_H=spec,elapsed=time.time()-t,peak=check()))
        readback([path])
if __name__=='__main__':main(float(sys.argv[1]),[int(i) for i in sys.argv[2:]])

