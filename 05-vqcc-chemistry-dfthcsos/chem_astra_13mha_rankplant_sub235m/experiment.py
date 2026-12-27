# SPDX-License-Identifier: Apache-2.0
"""Run the 7-bit grid search, separately from any higher resolution control."""
import time
from pathlib import Path
from refit import *
from qat import Angles
from fit import Fit,norm

def price_fn(kappa):
    # Approximate the excess L1 price when off tracks -1.48*sum(w).
    def fg(u,w,z,y):
        ab=(w.square()+1.e-10).sqrt()
        s=w.sum(1,True)
        a=(s.square()+1.e-10).sqrt()
        q=ab.sum(1,True)+.48*a
        dw=.5*kappa*(q*w/ab+(.48*q-1.48**2*a)*s/a)
        return .25*kappa*(q.square()-(1.48*a).square()).sum(),t.zeros_like(u),dw
    return fg

def shrink(v,u,w,B,C):
    # Exact single-deletion changes in the Frobenius objective, then relax the joint cut.
    r,b,c=w.shape
    if (b,c)==(B,C):return u,w
    y=makeY(u,w)
    err=v-y.T@y
    if C!=c:
        val=(2*np.sum((y@err)*y,axis=1)+np.sum(y*y,axis=1)**2).reshape(r,c)
        keep=np.sort(val.argsort(axis=1)[:,c-C:],axis=1)
        w=np.take_along_axis(w,keep[:,None,:],axis=2)
    if B!=b:
        assert C==c
        p=u[:,:,i]*u[:,:,j]*fac
        yr=w@y.reshape(r,c,-1)
        S=(w*w).sum(-1)
        EP=(p.reshape(r*b,-1)@err).reshape(r,b,-1)
        py=(p*yr).sum(-1)
        val=4*(EP*yr).sum(-1)-2*S*(EP*p).sum(-1)+2*(yr*yr).sum(-1)+2*py**2-4*S*py+S**2
        keep=np.sort(val.argsort(axis=1)[:,b-B:],axis=1)
        u=np.take_along_axis(u,keep[:,:,None],axis=1)
        w=np.take_along_axis(w,keep[:,:,None],axis=1)
    F=Fit(v,w.shape)
    F.reg=price_fn(2.e-6)
    x=train(F,asvec(gpu(u),gpu(w)),steps=1100 if B!=b else 550,hist=10,update=220,eps=.0015,report=550)
    a,d=F.split(x)
    return cpu(norm(a)).astype(float),cpu(d).astype(float)

def round_fit(v,u,w,b=7,steps=115,kind='normal'):
    # Quantize only after a staged sequence of joint solves. Frozen
    # rotations propagate through the exact balanced Givens chart.
    theta=encode(u)
    F=Angles(v,w.shape,b)
    F.reg=price_fn(1.4e-6)
    x=asvec(gpu(theta),gpu(w))
    chart=float((gpu(u)-F.forward_angles(gpu(theta))[0]).abs().max())
    assert chart<2.e-6,chart
    if kind=='deep':
        shares=np.r_[np.geomspace(.0006,.03,14),np.linspace(.045,.21,12),np.linspace(.24,.60,10),np.linspace(.68,1,6)]
    else:shares=[.002,.007,.015,.03,.055,.09,.15,.235,.35,.47,.63,.79,.92,1.]
    for p in shares:
        F.freeze(x,float(p))
        it=steps if p<1. else 2*steps
        x=train(F,x,steps=it,hist=10,update=it,eps=.00065,report=it)
    a,w=F.split(x)
    z=words(cpu(a).astype(float),b)
    u=from_words(z,b)
    return u,cpu(w).astype(float)

def study(path,B,C,source,deep=False):
    v,a,g0=load()
    with np.load(path) as z:u,w=z['V'].astype(float),z['W'].astype(float)
    u/=np.linalg.norm(u,axis=-1,keepdims=True)
    tag=f'{source}_{B}_{C}'
    cache=Path(tag+'_rounded.npz')
    out=Path(tag+'.json')
    if not cache.exists():
        u,w=shrink(v,u,w,B,C)
        y=makeY(u,w)
        err=float(np.linalg.norm(v-y.T@y))
        print(tag,'continuous mHa',1000*err,flush=True)
        u,w=round_fit(v,u,w,7,160 if deep else 100,'deep' if deep else 'normal')
        np.savez(cache,u=u,w=w,before=err)
    with np.load(cache) as z:u,w,err=z['u'],z['w'],float(z['before'])
    w,o,anchor,rows,ev,met=fitted(v,a,g0,u,w)
    ref=dict(source=source,input_sha256=sha(path),shape=list(w.shape),continuous_mHa=1000*err,rounded=met,tests=[])
    print(tag,'fitted',met,flush=True)
    out.write_text(json.dumps(ref,indent=2)+'\n')
    th=signed(np.vstack([rows,u.reshape(-1,76)]))
    base=np.rint(th).astype(int)%128
    deviation=np.max(np.abs(1-np.abs(np.sum(from_words(base,7)*np.vstack([rows,u.reshape(-1,76)]),axis=1))))
    assert deviation<2.e-12,deviation
    evs,U=np.linalg.eigh(a-unpack(anchor))
    ri,ci=linear_sum_assignment(-np.abs(rows@U))
    imp=stiffness(w,o,u,evs[ci])
    weight=node_cost(th,imp)
    save_submission(tag+'_uncoded',base,7,w,o)
    # Start with maximum compression. All branches start from exactly the
    # same calibrated fit, so their perturbation costs are comparable.
    for index in [2,1,0]:
        z,level=plant(th,weight,COUNTS[index])
        rank=mixed_rank(z)
        name=tag+'_p'+str(index)
        sd=((z-base+64)%128)-64
        print(name,'mixed rank',sum(rank),'changed',np.count_nonzero(sd),flush=True)
        wp,op,probe=refit(v,a,g0,z,w,anchor,it=220)
        save_submission(name,z,7,wp,op)
        probe.update(name=name,rank=rank,sum_r=sum(rank),raw_delta_ranks=ranks(z,7),levels=level.tolist(),
                     changed=int(np.count_nonzero(sd)),moves={str(d):int((sd==d).sum()) for d in np.unique(sd)})
        print(name,probe['calibrated'],flush=True)
        ref['tests'].append(probe)
        out.write_text(json.dumps(ref,indent=2)+'\n')
    return ref

if __name__=='__main__':
    t.backends.cuda.matmul.allow_tf32=False
    print('GPU',t.__version__,t.cuda.get_device_name(),flush=True)
    path=sys.argv[1]
    source=sys.argv[2]
    for combo in sys.argv[3:]:
        B,C=map(int,combo.split(','))
        study(path,B,C,source,deep=source.endswith('deep'))
        t.cuda.empty_cache()
