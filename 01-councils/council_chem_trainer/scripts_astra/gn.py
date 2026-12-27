"""A matrix-free damped Gauss-Newton control for stiff-first locking from a common fitted state."""
from discrete import *
from quant import audit
def operators(T,w,state,mask):
    u,z,y,A,ctx,e=state
    yf=y.reshape(-1,P); yy=yf@yf.T
    def push(x):
        da,dw=split(x,N-1)
        du=T.push(ctx[2]*mask*da,ctx)
        dz=jvp(u,du)[ids]
        return (tr(dw)@z+tr(w)@dz).reshape(-1,P)
    def hess(x):
        dy=push(x)
        gy=((yf@dy.T)@yf+yy@dy).reshape(y.shape)
        gu=vjp(u,add(w@gy))
        return vec(T.pull(gu,ctx)*ctx[2]*mask,z@tr(gy))
    return push,hess
def pcg(g,hess,pre,diag,free,deadline,num):
    x=np.zeros_like(g);r=-g*free;p=pre(r)*free;rz=dot(r,p);start=rz
    for i in range(num):
        if time.process_time()>=deadline:return x,i
        v=hess(p)+diag*p;pv=dot(p,v)
        if pv<1.e-28:return x,i+1
        alpha=rz/pv;x+=alpha*p;r-=alpha*v
        z=pre(r)*free;rz2=dot(r,z)
        if rz2<1.e-5*start:return x,i+1
        p=z+p*(rz2/rz);rz=rz2
    return x,num
def compare(seed,secs,mode='gn'):
    f=np.load(HERE/f'homflat{seed}.npz');u=f['u'];w=f['w']
    T=Tree(u,w);a=T.encode(u); fixed=np.zeros_like(a,bool)
    tic=time.process_time();wall=time.perf_counter()
    attempts=accepted=mv=0;mu=1.e-8
    for k,size in enumerate(np.rint(np.geomspace(2,a.size,17)).astype(int)):
        deadline=tic+.8*secs*(k+1)/17
        u,ctx=T.decode(a);z,y,e=model(u,w);A=add(w@y)
        score=dots(A,A)*ctx[2]**2;score[fixed]=np.inf
        fixed.ravel()[np.argsort(score.ravel())[-size:]]=True
        a[fixed]=np.rint(a[fixed]/step)*step
        w=sweep(T.decode(a)[0],w)
        free=vec(~fixed,np.ones_like(w))
        if mode=='lbfgs':
            lo=np.where(fixed,a,-np.inf);hi=np.where(fixed,a,np.inf)
            a,w,l,h=solve(a,w,deadline,'row',tree=T,box=(lo,hi),eps=4.e-5)
            attempts+=l;accepted+=h
            continue
        while time.process_time()<deadline:
            f0,g,state=fg(a,w,T);u,z,y,A,ctx,e=state
            pre=metric(state,w,'row',T,None,4.e-5)
            push,hess=operators(T,w,state,~fixed)
            diag=vec(mu+1.e-5*dots(A,A)*ctx[2]**2,np.full_like(w,10*mu+1.e-8))
            x,num=pcg(g,hess,pre,diag,free,deadline,30);mv+=num
            if num==0:break
            attempts+=1
            da,dw=split(x,N-1)
            pred=-dot(g,x)-.5*dot(x,hess(x))
            if pred<=1.e-20:break
            f1=fg(a+da,w+dw,T)[0]
            rho=(f0-f1)/pred
            if rho>.05:
                accepted+=1;a+=da;w+=dw
                mu=max(1.e-10,mu*(.35 if rho>.75 else 1.))
            else:mu=min(.01,10*mu)
    assert np.max(abs(a/step-np.rint(a/step)))<1.e-10
    raw=err(T.decode(a)[0],w)
    a,w,rec=polish(T,a,w,tic+secs,'pair')
    return dict(seed=seed,kind=mode,cpu=time.process_time()-tic,wall=time.perf_counter()-wall,
                attempts=attempts,accepted=accepted,mv=mv,raw=raw,**audit(T,a,w),**rec)
def test():
    u,w=start(42);T=Tree(u,w);a=T.encode(u);f,g,state=fg(a,w,T)
    mask=np.ones_like(a,dtype=bool);mask[::2,::2]=False
    push,hess=operators(T,w,state,mask)
    rng=np.random.default_rng(5507)
    d=rng.normal(size=len(g));x=rng.normal(size=len(g));da,dw=split(d,N-1)
    fwd=lambda t:model(T.decode(a+t*mask*da)[0],w+t*dw)[1].reshape(-1,P)
    fd=(fwd(1.e-6)-fwd(-1.e-6))/2.e-6
    v=push(d);q=state[2].reshape(-1,P).T@v;z=q+q.T
    check=[np.linalg.norm(fd-v)/np.linalg.norm(v),abs(dot(d,hess(x))-dot(x,hess(d))),
           abs(dot(d,hess(d))-.5*dot(z,z))]
    assert max(check)<1.e-8
    return check
if __name__=='__main__':
    check=test();out=[]
    for seed in [42,8731,5507]:
        for mode in ['gn','lbfgs']:
            row=compare(seed,10.,mode);print(row,flush=True)
            out.append(row);save('gn.json',dict(check=check,results=out,peak=peak()))
