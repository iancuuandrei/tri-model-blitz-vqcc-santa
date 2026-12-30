# SPDX-License-Identifier: Apache-2.0
"""CPU-only operator checks using the production rounding and guide methods."""
from working_set import limit_rss,peak_rss
limit_rss(202)
import os
assert os.environ['CUDA_VISIBLE_DEVICES']=='-1'
import numpy as np
from unittest.mock import patch
from v9_lock_repaired import Lock,StageLM,LM,t,STEP,N,basis
from types import SimpleNamespace
t.set_num_threads(1)
assert not t.cuda.is_initialized()
rng=np.random.default_rng(164)
def rounding(gentle):
    job=Lock.__new__(Lock)
    job.nu=3*75
    job.active=t.ones((3,75),dtype=t.bool)
    job.residual=t.zeros_like(job.active,dtype=t.float64)
    job.flips=0
    job.gentle=gentle
    job.period=t.ones_like(job.residual)
    if gentle:job.period[:,20:]=4
    job.offset=(job.period>1)*t.from_numpy(rng.integers(0,4,(3,75))).double()*STEP
    x=t.from_numpy(rng.uniform(-33,33,(3,75)))*STEP
    initial=x.clone()
    job.x=x
    job.split=lambda x:(x,None)
    g=t.from_numpy(rng.normal(size=(3,75)))*STEP
    h=t.from_numpy(rng.uniform(.1,2,(3,75)))
    job.prices=lambda:(g,h)
    job.lock(67,1)
    frozen=x.clone()
    mask=~job.active.clone()
    job.lock(job.nu,2)
    assert t.equal(x[mask],frozen[mask])
    for index in np.ndindex(3,75):
        v=float((initial[index]-job.offset[index])/(STEP*job.period[index]))
        candidates=[np.floor(v),np.ceil(v)]
        if gentle:
            off=round(float(job.offset[index]/STEP)); stride=int(job.period[index])
            candidates=[np.clip(z,np.ceil((-32-off)/stride),np.floor((31-off)/stride)) for z in candidates]
        vals=[]
        for z in candidates:
            d=z*STEP*float(job.period[index])+float(job.offset[index])-float(initial[index])
            vals.append(float(g[index])*d+.5*float(h[index])*d*d)
        expected=candidates[np.argmin(vals)]*STEP*float(job.period[index])+float(job.offset[index])
        assert abs(float(x[index])-expected)<1e-12
    assert job.flips>0 and not bool(job.active.any())
    return job.flips
def guide():
    obj=StageLM.__new__(StageLM)
    obj.u=t.zeros((1,2,N),dtype=t.float64)
    obj.w=t.zeros((1,2,2),dtype=t.float64)
    obj.th=t.from_numpy(rng.uniform(-.006,.006,(2,75)))
    ed=np.load('trees/T212_refined.npy')
    amp=t.from_numpy(rng.uniform(.2,1.0,(2,75)))
    obj.chart=SimpleNamespace(ed=ed,forward=lambda th:(None,(amp,)))
    obj.guide=t.from_numpy(rng.uniform(.1,.4,(2,75)))
    obj.period=t.ones_like(obj.th)
    obj.period[:,20:]=4
    obj.offset=0.
    obj.active=t.ones_like(obj.th,dtype=t.bool)
    obj.grad=obj.join(obj.u,obj.w)
    obj.loss=0.
    with patch.object(LM,'linearize',lambda obj:None), patch.object(LM,'normal',lambda obj,v:0*v):
        obj.linearize()
        v=t.from_numpy(rng.normal(size=tuple(obj.grad.shape)))
        d=(obj.T@obj.split(v)[0].view(-1,N,1)).squeeze(-1)/amp
        eps=1.e-6
        f0=float(obj.penalty(obj.th))
        fp=float(obj.penalty(obj.th+eps*d))
        fm=float(obj.penalty(obj.th-eps*d))
        err1=abs((fp-fm)/(2*eps)-float(obj.grad@v))
        err2=abs((fp+fm-2*f0)/eps**2-float(v.float()@obj.normal(v.float())))
        assert err1<1.e-7 and err2<.001,(err1,err2)
    return err1,err2
print('Dense and constrained non-nearest choices',rounding(False),rounding(True))
print('Guide finite difference abs errors',guide())
print('Peak RSS',peak_rss())
assert peak_rss()<=240000000 and not t.cuda.is_initialized()
