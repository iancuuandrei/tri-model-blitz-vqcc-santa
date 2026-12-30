# SPDX-License-Identifier: Apache-2.0
from project129 import *
import trellis129 as tr129
from shared_residue import _requirements
def permute(q,e,g,h,j):
    # Reorder only commuting rotations inside the uncommitted prefix.
    stop=5*(j+1)
    prior=_requirements(e)
    todo=set(range(stop)); order=[]
    cost=h/(1+(h/1e-6)**.55)
    while todo:
        avail=todo-{prior[k] for k in todo}
        if len(order)<5:
            k=min(avail,key=lambda k:cost[:,k].sum())
        elif len(order)<10:
            b=order[len(order)-5]
            k=min(avail,key=lambda k:(np.minimum(h[:,b],h[:,k])**.72).sum())
        else:
            k=max(avail)
        order.append(k);todo.remove(k)
    take=order[::-1]+list(range(stop,75))
    assert np.max(abs(co.decode(q,e)-co.decode(q[:,take],e[take])))<1.e-11
    return q[:,take].copy(),e[take].copy(),g[:,take],h[:,take]
def lockpair(p,base,j,spec,seed):
    q,e,w,o=source(base)
    grid=Grid(p,q[N:],w,e)
    g,h=tr129.costs(grid,q[:N],o)
    del grid
    flush()
    trial=[]
    for aa in range(2 if j>=10 else 1):
        sd=seed+aa*257
        if not spec:
            a,b,c,d=tr129.arrange(q,e,g,h,{j:16},sd,3400,.14)
        elif j not in spec and aa==0:
            a,b,c,d=permute(q,e,g,h,j)
        else:
            a,b,c,d=q,e,g,h
        z=tr129.cost(a,c,d)*float(4e6*STEP**2)
        z[:N]*=.14
        part=tr129.Part(j-1,j+1,16,sd,z,True)
        if not spec:
            ix=tr129.match([part],a,95,sd,rounds=5,tries=2)
            # Within a bank, Hungarian assignments are tied. Spread the
            # cheapest quartet pivots, reserve unconstrained slots for hard rows.
            order=cpu(ix).copy()
            cost=cpu(part.prices[0].mean(1))
            for z0 in range(0,len(q),16):
                seg=np.arange(z0,min(z0+16,len(q)))
                for lo in (0,76, *range(171,len(q),95)):
                    hi=76 if lo==0 else lo+95
                    if hi<=z0 or lo>=z0+16:continue
                    sl=seg[(seg>=lo)&(seg<hi)]
                    target=np.array([z0+l for l in [6,7,14,15,0,2,4,1,3,5,8,10,12,9,11,13] if z0+l in sl])
                    order[target]=order[sl][np.argsort(-cost[order[sl]])]
            ix=gpu(order,t.long)
            part.retag(ix,np.random.default_rng(sd))
        else:
            ix=tr129.rngs(len(q))
            part.seed(a,ix,np.random.default_rng(sd))
            part.retag(ix,np.random.default_rng(sd))
        ixh=cpu(ix)
        q1=a[ixh].copy()
        q1[:,part.sl],v=part.trace(ix,36)
        w1=w.reshape(-1,29)[ixh[N:]-N].reshape(w.shape)
        price=float(v.sum())
        trial.append((price,q1,b,w1,o))
        del part,z
        flush()
        guard(t)
    _,q,e,w,o=min(trial,key=lambda x:x[0])
    return q,e,w,o
def follower(p,base,name,j,spec,l12,sd):
    guard(t)
    q,e,w,o=lockpair(p,base,j,spec,sd)
    spec[j]=16;l12.add(j)
    audit(q,spec,l12)
    log('projection',name=name,base=base,j=j,rank=16,L=12,**metrics(p,q,e,w,o))
    q0=q.copy()
    w0=w.copy()
    q,w=relock(p,name,q,e,w,spec,steps=22 if j>=12 else 8)
    q,w=gridrun(p,q,e,w,spec,name,2 if j>=10 else 1)
    audit(q,spec,l12)
    w=covariance(co.decode(q[N:],e).reshape(*w.shape[:2],N),w,w.shape[-1],p.target,4)
    x=p.chem;x.e=e
    # Compare with untouched 7-bit free leaders and the matching old weights.
    y=co.tensor(co.decode(q[N:],e),w)
    w,o=co.gap_retract(x,y,w,o)
    m=metrics(p,q,e,w,o)
    log('psd',name=name,**m)
    y=co.tensor(co.decode(q[N:],e),w)
    H=x.base-full(o.ravel()@y)
    q[:N],err=tr129.anneal(q[:N],e,H,mask(spec),sd,n=44 if j>=12 else 0)
    if err>.020 and m['e2_mHa']<24:
        o=co.absorb_one(x,y,w,o,co.decode(q[:N],e),cut=.0198)
        w,o=co.gap_retract(x,y,w,o)
    guard(t)
    if m['e2_mHa']<24:
        w,o,st=co.fit(x,q,w,o,260 if m['e2_mHa']<21 else 76,4.,6e-7,.01984)
        log('fit',name=name,**st)
    else:
        w,o=rotate(w,o,32)
    return endpoint(p,name,q,e,w,o,spec,l12,6 if j>=10 else 3,.005)
def chain(p,arm):
    if not hasattr(tr129,'lib'):tr129.compiled()
    base='margin_fit1' if arm=='m' else 'three_fit2'
    spec={} if arm=='m' else {10:20,12:20,14:18}
    l12=set()
    for j in [14,12,10,8,6,4,2]:
        name=arm+str(j)
        if not (ROOT/'runs'/(name+'.npz')).exists():
            follower(p,base,name,j,spec,l12,1290+j+100*(arm=='t'))
            flush()
        spec[j]=16;l12.add(j)
        base=name
