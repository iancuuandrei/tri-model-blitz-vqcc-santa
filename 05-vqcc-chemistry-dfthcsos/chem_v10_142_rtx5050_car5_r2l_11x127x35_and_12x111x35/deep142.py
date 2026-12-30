# SPDX-License-Identifier: Apache-2.0
"""Slower prefix locking with a gentle first tranche, and adaptive edge placement."""
from series142 import *
from fast142 import _native
def gradual(p,q,e,w,locked,car,stages=25,steps=52):
    u=co.decode(q[76:],e)
    a=Lock(p,e,u,w,beta=1.6e-7)
    mid=gpu((np.tile(car[76:],(1,15))*64).astype(float))
    a.x=a.join((mid+(gpu(q[76:])-mid+64).remainder(128)-64)*STEP,gpu(w))
    a.active[:,gpu(locked,t.bool)]=False
    free=int(a.active.sum())
    hist=[]
    for i in range(stages):
        a.solve(steps if i else 5*steps)
        th,ww=a.split(a.x)
        th.copy_((th/STEP).maximum(mid-32).minimum(mid+31)*STEP)
        hist.append(a.anchor())
        progress=(i+1)/stages
        target=round(free*np.sin(np.pi*.5*progress**1.25)**2)
        need=target-free+int(a.active.sum())
        if need:
            a.lock(a.nu-free+target,i)
            a.guide*=.2+5*progress**2
    assert not a.active.any()
    th,w=a.state()
    out=(np.rint(th/STEP)%128).astype('u1')
    assert np.array_equal(out[:,locked],q[76:,locked])
    assert np.array_equal(parity(out),np.tile(car[76:],(1,15)))
    q[76:]=out
    log('slow_relax',hist=hist,steps=a.it,free=free,snapped=a.anchor(),**stats())
    return q,w,hist
def rearranged(p,src,layout,j,m,seed,tag):
    q,e,w,o=load(src)
    car=alg.make_car5_rows(len(q));locked=mask(layout)
    assert not locked[(j-1)*5:j*5+5].any()
    grid=Grid(p,q[76:],w,e);g,h=costs(grid,q[:76],o);del grid
    flush()
    spec=np.array([[(j-1)*5,10,30-m]],'i4')
    order=np.arange(75,dtype='i4')
    z=np.ascontiguousarray(np.log2(np.maximum(1e-22,h)),'f8')
    E=np.ascontiguousarray(e,'i4')
    protected=np.ascontiguousarray(locked,'i4')
    fn=_native.arrange
    fn.restype=ct.c_double
    ptr=lambda x:ct.c_void_p(x.ctypes.data)
    obj=fn(len(h),1,ptr(spec),ptr(E),ptr(z),ptr(order),seed,4200,ct.c_double(.073),ct.c_double(1.),ct.c_double(.69),ptr(protected))
    assert np.array_equal(e[order][locked],e[locked])
    q2=frame(q[:,order],e[order],np.tile(car,(1,15))*64)[0]
    diff=float(abs(1-abs((co.decode(q2,e[order])*co.decode(q,e)).sum(1))).max())
    assert diff<1e-11 and np.array_equal(q2[:,locked],q[:,locked])
    check(q2,car,layout)
    out=export(tag,q2,e[order],w,o,'exports')
    log('permutation',tag=tag,source=src.stem,sha=sha(out),loss=obj,max_ray_error=diff,order=order.tolist())
    return out
def best(track):
    opts=[]
    for file in Path('receipts').glob('*.wave.json'):
        doc=json.loads(file.read_text())
        if not doc['best']['passed']:continue
        if doc['projection']['ccx'][0]!=(286.5 if track==11 else 276.5):continue
        opts.append((doc['projection']['score'],Path('exports/'+doc['tag']+'.npz')))
    return min(opts)[1]
def refine(p,src,prior,tag):
    q=load(src)[0]
    out,doc=repair(p,src,prior(src),q,tag,dict(src=src.stem,mode='slower prefix'),relax=True,cycles=1,iters=110)
    return out
def loop(p,track,prior,limit,seed=7139):
    src=best(track)
    while not done(limit):
        layout=prior(src)
        j=min(layout)-2
        if j<2:break
        key=f'g{track}_b{j}'
        ref=rearranged(p,src,layout,j,20,seed,key+'_reorder')
        out=fit_wave(p,ref,layout,j,('trellis',20,15),key+'_m20',seed=seed)
        if not success(out):break
        src=out
    log('alternate_done',track=track,best=best(track).stem,elapsed=clock()-start)

