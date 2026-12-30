# SPDX-License-Identifier: Apache-2.0
"""Trust-region experiment. Clipped physical displacements, joint P selection,
an exact conditional PSD sweep and discrete changes to both adjacent deltas.
"""
from train85 import *


def micro(x,q,w,o,H,n,L,P,steps=4,seed=85):
    head=5*(14-n)
    initial=bank.signed(q[:,head:]).astype(float)
    shape=(A,n+1,5)
    parity=om.parity_loss_l12 if L==12 else om.parity_loss_l6
    rng=np.random.default_rng(seed)
    hh=H[:,head:].copy()
    radius=np.minimum(.42,np.sqrt(1.e-10/(hh+1.e-22)))
    t=(initial+radius*rng.uniform(-.45,.45,initial.shape)).clip(-32,31)
    log=[]
    phys=q.astype(float)
    for k in range(steps):
        mu=.00025*4**k
        phys[:,head:]=q[:,head:].astype(float)+(t-initial)
        g=grad_theta(x,phys,w,o,alpha=.025)[:,head:]
        p,gp=parity(t.reshape(shape),P,return_grad=True,rank_weight=.35)
        gp=gp.reshape(t.shape)
        dt=(-(g+mu*gp)/(4*hh+mu*2.e-5+1e-14))
        dt=dt.clip(-.4*radius,.4*radius)
        t=(initial+(t+dt-initial).clip(-radius,radius)).clip(-32,31)
        log.append(dict(mu=mu,soft=p,chem_grad_norm=np.linalg.norm(g),xor_grad_norm=np.linalg.norm(gp),
                        step_rms=np.sqrt(np.mean(dt**2)),anchor_cost=np.sum(hh*(t-initial)**2)))
    return t.reshape(shape),log,parity(t.reshape(shape),P,rank_weight=.35)


def proj85(x,c,n,m,L,trials=8,steps=4,seed=85,learn=True,grid=True):
    q,w,H,info=order(x,c,n,L,seed=seed)
    t0=time.time();head=5*(14-n);shape=(A,n+1,5)
    src=q[:,head:].reshape(shape);h=H[:,head:].reshape(shape)
    best=None;costs={}
    for s in ([82,85,87] if m<30 and learn else [82]):
        P=bank.output_basis(m,s)
        if steps:
            t,trace,last=micro(x,q,w,x.o,H,n,L,P,steps,seed)
        else:
            t=bank.signed(src).astype(float);trace=[];last=None
        if m==30 and L==6 and grid:
            fit=om.grid_recover(src,h,t)
        else:
            fit=om.project_chain(src,h,P,L,trials=trials,seed=seed,target=t)
        cost=h*(bank.signed(fit['words'])-bank.signed(src))**2
        # Select one output basis for the entire code, never one per bank.
        score=cost[N:].sum()+.15*cost[:N].sum()
        costs[s]=score
        if best is None or score<best[0]:
            best=(score,s,fit['words'],cost,trace,last)
    _,s,r,cost,trace,last=best
    q[:,head:]=r.reshape(A,-1)
    meta=dict(m=m,L=L,n=n,c=c,seed=seed,rankseed=s,trials=trials,soft_trace=trace,soft_after=last,
              P_search=costs,H_after=cost.sum(),H_two=cost[N:].sum(),H_one=cost[:N].sum(),
              time_project=time.time()-t0,peak_projection=rss(),grid=grid and m==30 and L==6,order=info['key'])
    print('trust projection',meta,flush=True)
    return q,w,x.o,meta


def tighten(x,q,w,o,meta,name,rounds=14,refresh=True,its=105,frac=.003):
    n,m,L=meta['n'],meta['m'],meta['L']
    head=5*(14-n);P=bank.output_basis(m,meta['rankseed'])
    t=time.time()
    q,w,o,fit=stable(x,q,w,o,head,its=its,alpha=.065,frac=frac,eta=1.35e-6,rounds=15)
    print(name,'W',time.time()-t,fit,flush=True)
    trace=[];reopened=[]
    for it in range(rounds):
        if refresh and it in (1,rounds//2):
            # Reopen all endpoints together. Re-price on the physical
            # residual, retain the exact code and record delta edits.
            q,w,o,stat=conditional(x,q,w,o,n,L,P,.055,2)
            reopened.append(stat);print('reopen',stat,flush=True)
        a=.085 if it<5 else .038
        q,loc,take=propose(x,q,w,o,head//5,P,a,False,210 if it<5 else 140)
        w,o=gap_retract(x,tensor(decode(q[N:],x.e),w),w,o)
        q=polish_one_shared(x,q,w,o,head//5)
        trace.append((loc,take))
    verify(x,q,P,L,n)
    store_table('tables/'+name+'.npz',q,x.e,w,o)
    meta.update(peak=check(),fit=fit,trace=trace,delta_reopened=reopened,elapsed_recovery=time.time()-t,pid=os.getpid())
    save('results/'+name+'.json',meta)
    print(name,'refined',time.time()-t,flush=True)


def experiment(spec):
    mode,c,n,m,L,trials,rounds=spec.split(',')
    c,n,m,L,trials,rounds=map(int,(c,n,m,L,trials,rounds))
    name=f'{mode}_{c}_{n}_{m}_{L}';path='tables/'+name+'.npz'
    if Path(path).exists():return path
    x=load(c)
    if mode.startswith('R'):
        source=mode[1:]+name[len(mode):]
        z=np.load('tables/'+source+'.npz')
        # A resumed terminal chart carries its own ordered Givens tree.
        x.e=z['tree_edges']
        q=z['angle_words'];w=z['W'];o=z['H2_I']-w.sum(1)
        meta=json.loads(Path('results/'+source+'.json').read_text())
        meta.update(source=source,mode=mode)
        tighten(x,q,w,o,meta,name,rounds,refresh=False,its=125,frac=.003)
    else:
        q,w,o,meta=proj85(x,c,n,m,L,trials,steps=0 if mode=='G' else 4,learn=mode=='CP')
        meta.update(mode=mode)
        if mode=='CP':tighten(x,q,w,o,meta,name,rounds,refresh=True,its=90,frac=.015)
        else:finish(x,q,w,o,meta,name,rounds)
    return path

if __name__=='__main__':
    for s in sys.argv[1:]:
        file=experiment(s)
        gc.collect()
        if not Path('receipts/'+Path(file).stem+'.json').exists():readback([file])
    check()
