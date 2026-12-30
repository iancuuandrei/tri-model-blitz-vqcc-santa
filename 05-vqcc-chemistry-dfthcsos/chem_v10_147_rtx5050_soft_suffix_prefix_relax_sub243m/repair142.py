# Modified for V10-147. SPDX-License-Identifier: Apache-2.0
# SPDX-License-Identifier: Apache-2.0
from solve142 import *
def prefix_relax(p,q,e,w,locked,car,stages=10,steps=32):
    # The initial coordinates are the physical car5 chart, including the signs.
    u=co.decode(q[76:],e)
    a=Lock(p,e,u,w,beta=1.5e-7)
    mid=gpu((np.tile(car[76:],(1,15))*64).astype(float))
    words=gpu(q[76:])
    a.x=a.join((mid+(words-mid+64).remainder(128)-64)*STEP,gpu(w))
    # Keep every constrained column bit-exact, even on disjoint-even paths.
    a.active[:,gpu(locked,t.bool)]=False
    free=int(a.active.sum())
    hist=[]
    for j in range(stages):
        a.solve(steps if j else steps*3)
        th,ww=a.split(a.x)
        th.copy_((th/STEP).maximum(mid-32).minimum(mid+31)*STEP)
        assert np.array_equal((np.rint(cpu(th)/STEP)%128).astype('u1')[:,locked],q[76:,locked])
        hist.append(a.anchor())
        # Lock confident sites first while increasing the periodic grid penalty.
        target=round(free*(1-(1-(j+1)/stages)**1.35))
        need=target-free+int(a.active.sum())
        if need:
            a.lock(a.nu-free+target,j)
            a.guide*=1+10*(j/stages)**3
        if not a.active.any():break
    th,w=a.state()
    out=(np.rint(th/STEP)%128).astype('u1')
    assert np.array_equal(out[:,locked],q[76:,locked])
    assert np.array_equal(parity(out),np.tile(car[76:],(1,15)))
    q[76:]=out
    log('relax',hist=hist,steps=a.it,free=free,snapped=a.anchor(),**stats())
    return q,w,hist
def repair(p,src,layout,q,tag,info,relax=False,cycles=3,iters=320):
    tm=clock()
    old,e,w,o=load(src)
    raw=re.rawmodel(e)
    car=alg.make_car5_rows(len(q));locked=mask(layout)
    fixed=q[:,locked].copy()
    check(q,car,layout)
    hist=[]
    if relax:
        q,w,hist=prefix_relax(p,q,e,w,locked,car)
        assert np.array_equal(q[:,locked],fixed)
        check(q,car,layout)
        flush()
    grid=Grid(p,q[76:],w,e)
    grid.canonical=True
    grid.mid=gpu(np.tile(car[76:],(1,15))*64)
    grid.forbid[:,gpu(locked,t.bool)]=True
    sweeps=[]
    for i in range(cycles):
        grid.refit(6)
        zeros=0
        if locked.all():break
        for k in range(8 if i==0 else 5):
            n,improve=grid.sweep(k%2==1)
            assert np.array_equal((np.rint(cpu(grid.q))%128).astype('u1')[:,locked],fixed[76:])
            sweeps.append([n,improve])
            zeros=0 if n else zeros+1
            if zeros==2:break
    grid.refit(8)
    q[76:]=(np.rint(cpu(grid.q))%128).astype('u1')
    w=cpu(grid.w)
    del grid
    flush()
    u=co.decode(q[76:],e).reshape(*w.shape[:2],76)
    p.chem.prev=None
    w,o,_=p.chem.correct(u,w)
    records=[];states=[]
    def record(label,**kw):
        assert np.array_equal(q[:,locked],fixed)
        ranks=check(q,car,layout)
        metrics=re.screen(raw,q,e,w,o)
        row=dict(label=label,passed=passing(metrics),metrics=metrics,seconds=clock()-tm,**kw)
        records.append(row)
        states.append((q.copy(),w.copy(),o.copy()))
        log('repair',tag=tag,**row,**stats())
        return metrics
    record('grid')
    y=co.tensor(u,w)
    w,o=co.gap_retract(raw,y,w,o)
    w,o=co.rotate(w,o,120)
    def absorb(rounds):
        nonlocal o,w
        y=co.tensor(u,w)
        H=raw.base-co.unpack(o.ravel()@y)
        q[:76],rows,err=co.polish_one(H,q[:76],e,rounds=rounds,protected=locked)
        o=co.absorb_one(raw,y,w,o,rows,cut=.01945)
        w,o=co.gap_retract(raw,y,w,o)
        assert np.array_equal(q[:,locked],fixed)
        return err
    record('absorb',before_absorb=1000*absorb(12))
    for i,eta in enumerate((1.2e-6,3e-7,1e-7)):
        err=absorb(12)
        w,o,st=co.fit(raw,q,w,o,iters,12.,eta,.01982)
        m=record('joint'+str(i),solver=st,before_absorb=1000*err)
    if 19.65<m['e1_mHa']<23 and m['e2_mHa']<21:
        q,o,details=monotone(raw,q,e,u,w,o,locked,cycles=2)
        record('snap',snap=details)
    def key(i):
        row=records[i];m=row['metrics']
        return (not row['passed'],max(0,max(m['e1_mHa'],m['e2_mHa'])-20),m['e2_mHa']+.2*max(0,m['lambda_eff']-46.94)+.04*max(0,m['e1_mHa']-19.55))
    best=min(range(len(records)),key=key)
    q,w,o=states[best]
    out=export(tag,q,e,w,o,'exports')
    m=records[best]['metrics']
    receipt=dict(tag=tag,source=src.stem,source_sha=sha(src),sha256=sha(out),layout=layout,rank=check(q,car,layout),projection=price(len(q),layout,m['lambda_eff']),trial=info,relax=hist,sweeps=sweeps,steps=records,best=records[best],seconds=clock()-tm)
    save('receipts/'+tag+'.wave.json',receipt)
    log('wave',tag=tag,passed=passing(m),seconds=clock()-tm,score=receipt['projection']['score'],**m,**stats())
    flush()
    return out,receipt


