"""Keep independent directions, slots per group and total copies fixed as multiplicity changes.
One run is a sensitivity experiment and is not an estimate of 76-orbital accuracy."""
from r2_fit import *
def incidence(factor):
    if factor==1:return np.arange(120).reshape(3,40)
    if factor==2:return ids.copy()
    if factor==4:return np.vstack((ids,np.random.default_rng(9023452).permutation(120)[ids]))
    raise ValueError(factor)
def run(factor,seed,cpu):
    tie=incidence(factor);r=len(tie);c=96//r
    H=np.zeros((120,120),bool)
    for row in tie:H[np.ix_(row,row)]=True
    assert (np.bincount(tie.ravel())==factor).all() and c*r==96
    md=T.Model(M,tie,c);ch=T.Chart(T.balanced_tree(24),7)
    pr=T.ProbUReg(md,ch,c=.01*(np.pi/32)**2/12.)
    x0=pr.join(*md.random_init(seed))
    tic=time.process_time();history=[]
    x,f=T.plbfgs(pr,x0,10**7,tmax=cpu,hist=history)
    u,w=pr.split(x);pre=md.e2(u,w);at=time.process_time()
    start_e=md.e2(*pr.split(x0))
    h=T.ProbTheta(md,ch);x=h.join(ch.encode(u),w)
    trace=[];num=0
    for i,lev in enumerate(np.geomspace(.003,1.,40)):
        th,w=h.split(x);v,a=ch.decode(th);z,p,Y=md.core(v,w)
        score=(a*a*dots(md.carriers(w,Y),md.carriers(w,Y))).ravel()
        score[~h.free]=np.inf
        pick=np.argsort(-score)[:round(lev*len(score))]
        h.free[pick]=False
        th.ravel()[pick]=np.rint(th.ravel()[pick]/ch.step)*ch.step
        if not h.free.any():break
        remaining=cpu*(i+1)/39-(time.process_time()-at)
        if remaining>0:
            it=[];x,_=T.plbfgs(h,x,10**6,update=40,tmax=remaining,hist=it)
            num+=len(it)
    th,w=h.split(x);u=ch.decode(th)[0]
    assert np.max(abs(th/ch.step-np.rint(th/ch.step)))<1.e-10
    w,_,sweeps=md.w_solve(u,w,sweeps=100,tol=1.e-12)
    hard=md.e2(u,w);q=np.sqrt(max(0,hard**2-pre**2))
    return dict(seed=seed,mult=factor,N=md.N,R=r,C=c,RC=r*c,B=40,pairs=H.sum(),start=start_e,continuous=pre,hard=hard,q=q,
                ratio=q/pre,continuous_steps=len(history),quant_steps=num,continuous_cpu=at-tic,
                quant_cpu=time.process_time()-at,sweeps=sweeps)
if __name__=='__main__':
    out=[]
    for mult in [2,4,1]:
        trial=run(mult,17,30.);print(trial,peak(),flush=True)
        out.append(trial);save('r2_ties.json',dict(data=out,peak=peak()))
