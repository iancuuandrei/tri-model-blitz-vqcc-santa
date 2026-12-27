"""Paired CPU-time trials. Time covers locks, gradients, weight solves, and integer search.
The equality-constrained probe freezes a single low delta plane in five lanes."""
from discrete import *
def consensus(T,a,w):
    u,ctx=T.decode(a); m=ctx[2]
    # Tie the low bit of each lane across all successive payloads. Padded lanes are zero.
    q=a/step; cost=(q-2*np.rint(q/2))**2-(q-1-2*np.rint((q-1)/2))**2
    origins=np.zeros_like(q)
    for k in range(5):
        val=(cost[:,k::5]*m[:,k::5]**2).sum(1)>0
        if k>=3:val[:]=False
        origins[:,k::5]=val[:,None]
    return origins
def grid(a,origin):return step*(origin+2*np.rint((a/step-origin)/2))
def audit(T,a,w):
    u,ctx=T.decode(a)
    return dict(e=err(u,w),out=floor(u),dead=int((abs(ctx[2])<1e-14).sum()),
                changes=int((((np.rint(a[:,5:]/step)-np.rint(a[:,:-5]/step))%2)!=0).sum()))
def run(seed,kind,secs,source='homflat'):
    init=np.load(HERE/f'{source}{seed}.npz');u=init['u'];w=init['w']
    T=Tree(u,w);a=T.encode(u);initial=err(u,w)
    tic=time.process_time();wall=time.perf_counter();count=acc=ns=0
    pair=kind in ['lockpair','sinpair','directpair']
    hascode=kind in ['code','after']
    origin=consensus(T,a,w) if kind=='code' else None
    if kind=='plane':
        # Include the MSB as the first binary split. Prefix bins contain integer points only.
        lim=np.full(a.shape,-64.);hi=lim+127
        for k in range(7):
            mid=(lim+hi+1)/2
            right=np.rint(a/step)>=mid
            lim=np.where(right,mid,lim);hi=np.where(right,hi,mid-1)
            a=np.clip(a,step*lim,step*hi)
            w=sweep(T.decode(a)[0],w);ns+=1
            a,w,l,h=solve(a,w,tic+.8*secs*(k+1)/7,'row',tree=T,box=(step*lim,step*hi),eps=4.e-5)
            count+=l;acc+=h
    elif kind in ['lock','lockpair','code','after','lockschur']:
        stages=33
        fixed=np.zeros_like(a,dtype=bool);orderlock=[]
        # Geometrically growing chunks in number of locked angles.
        for k,size in enumerate(np.rint(np.geomspace(2,a.size,stages)).astype(int)):
            U,ctx=T.decode(a);z,y,e=model(U,w)
            score=dots(add(w@y),add(w@y))*ctx[2]**2
            score[fixed]=np.inf
            fixed.ravel()[np.argsort(score.ravel())[-size:]]=True
            assert fixed.sum()==size
            tgt=step*np.rint(a/step) if origin is None else grid(a,origin)
            a[fixed]=tgt[fixed]
            lo=np.where(fixed,tgt,-np.inf);hi=np.where(fixed,tgt,np.inf)
            w=sweep(T.decode(a)[0],w);ns+=1
            a,w,l,h=solve(a,w,tic+.80*secs*(k+1)/stages,'schur' if kind=='lockschur' else 'row',
                              tree=T,box=(lo,hi),eps=4.e-5)
            count+=l;acc+=h
    elif kind in ['sin','sinpair']:
        for k,tau in enumerate(np.r_[np.geomspace(.94,.048,16,endpoint=False),np.geomspace(.048,.0007,14),.00025,.0001,.00004]):
            U,ctx=T.decode(a);z,y,e=model(U,w)
            s=np.sqrt(dots(add(w@y),add(w@y)))*np.abs(ctx[2])
            h=np.clip(.008*np.minimum(15,s/tau)**8,1.e-8,2.)
            if k>=30:h.fill([2.,12.,72.][k-30])
            a,w,l,b=solve(a,w,tic+.80*secs*(k+1)/33,'row',tree=T,pen=(h,64.,0.),eps=4.e-5)
            count+=l;acc+=b
    elif kind!='directpair':raise ValueError(kind)
    a=step*np.rint(a/step)
    raw=err(T.decode(a)[0],w)
    if kind=='after':origin=consensus(T,a,w);a=grid(a,origin)
    mid=err(T.decode(a)[0],w)
    if hascode:
        # Fixed feasible residues. Weight-only descent under exactly the same code.
        us=T.decode(a)[0]; it=0
        while time.process_time()<tic+secs:
            w=sweep(us,w);it+=1
        ns+=it;stats={'tail_sweeps':it}
        assert np.all((np.rint(a/step)-origin)%2==0)
    else:a,w,stats=polish(T,a,w,tic+secs,'pair' if pair else 'single')
    cpu=time.process_time()-tic; wall=time.perf_counter()-wall
    assert np.max(abs(a/step-np.rint(a/step)))<1.e-10
    return dict(seed=seed,kind=kind,source=source,cpu=cpu,wall=wall,evals=count,accepted=acc,
                pre_sweeps=ns,start=initial,raw=raw,before_tail=mid,**audit(T,a,w),**stats)
if __name__=='__main__':
    secs=float(sys.argv[1]);out=[]
    kinds=['sin','lock','plane','directpair','lockpair','sinpair','code','after','lockschur']
    name='quant'
    if len(sys.argv)>2:
        name=sys.argv[2];kinds=sys.argv[3:]
    for i,seed in enumerate([42,8731,5507]):
        for kind in np.roll(kinds,3*i).tolist():
            rec=run(seed,kind,secs)
            print(rec,flush=True);out.append(rec)
            save(name+'.json',dict(cpu_per_arm=secs,results=out,peak=peak()))
