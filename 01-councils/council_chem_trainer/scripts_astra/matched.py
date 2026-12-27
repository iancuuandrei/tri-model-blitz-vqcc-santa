"""Fixed evaluation counts, identical annealed table for each pair of integer-search tails."""
from discrete import *
def common(seed,src):
    f=np.load(HERE/f'{src}{seed}.npz');u=f['u'];w=f['w'];T=Tree(u,w);a=T.encode(u)
    initial=err(u,w); evaluations=0;tic=time.process_time()
    for k,tau in enumerate(np.r_[np.geomspace(.94,.048,16,endpoint=False),np.geomspace(.048,.0007,14),.00025,.0001,.00004]):
        U,ctx=T.decode(a);z,y,e=model(U,w);A=add(w@y)
        s=np.sqrt(dots(A,A))*np.abs(ctx[2])
        h=np.clip(.008*np.minimum(15,s/tau)**8,1.e-8,2.)
        if k>=30:h.fill([2.,12.,72.][k-30])
        a,w,l,b=solve(a,w,np.inf,'row',tree=T,pen=(h,64.,0.),eps=4.e-5,limit=36)
        evaluations+=l
    a=step*np.rint(a/step)
    raw=err(T.decode(a)[0],w)
    w=sweep(T.decode(a)[0],w,2)
    return T,a,w,dict(seed=seed,src=src,start=initial,evals=evaluations,
                       raw=raw,refit=err(T.decode(a)[0],w),head_cpu=time.process_time()-tic)
def paired(T,a,w,allow):
    rng=np.random.default_rng(5507);n=up=both=0;worst=0.; tic=time.process_time()
    for _ in range(10):
        for seq in rng.permutation(D).reshape(-1,20):
            a,w,(k,h,defect)=search(T,a,w,seq,pair=allow)
            n+=k;up+=h;both+=int(k==2);worst=max(worst,defect)
        w=sweep(T.decode(a)[0],w)
    return dict(cpu=time.process_time()-tic,e=err(T.decode(a)[0],w),accepted=n,
                pairs=both,uphill=up,max_defect=worst)
if __name__=='__main__':
    out=[]
    for seed in [42,8731,5507]:
        for src in ['homflat','vp','flat']:
            T,a,w,r=common(seed,src)
            for mode in [False,True]:
                r['pair' if mode else 'single']=paired(T,a,w,mode)
            print(r,flush=True)
            out.append(r);save('matched.json',dict(results=out,peak=peak()))
