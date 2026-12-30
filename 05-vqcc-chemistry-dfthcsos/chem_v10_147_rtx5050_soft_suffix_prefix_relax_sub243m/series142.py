# SPDX-License-Identifier: Apache-2.0
from fast142 import *
from table import export
import fast142
def tune(p,src,tag,layout,maxiter=135):
    if Path('receipts/'+tag+'.wave.json').exists():return Path('exports/'+tag+'.npz')
    q,e,w,o=load(src)
    raw=re.rawmodel(e)
    u=co.decode(q[76:],e).reshape(*w.shape[:2],76)
    lock=mask(layout);car=alg.make_car5_rows(len(q));fixed=q[:,lock].copy()
    check(q,car,layout)
    tm=clock()
    records=[];states=[]
    for i,(eta,alpha) in enumerate([(1.2e-6,9.),(3.e-7,17.),(1.e-7,32.)]):
        y=co.tensor(u,w)
        w,o=co.gap_retract(raw,y,w,o)
        w,o=co.rotate(w,o,120)
        y=co.tensor(u,w)
        h=raw.base-co.unpack(o.ravel()@y)
        q[:76],r,err=polish(h,q[:76],e,protected=lock)
        o=co.absorb_one(raw,y,w,o,r,cut=.01945)
        w,o=co.gap_retract(raw,y,w,o)
        w,o,st=co.fit(raw,q,w,o,maxiter,alpha,eta,.01985)
        y=co.tensor(u,w)
        h=raw.base-co.unpack(o.ravel()@y)
        q[:76],_,_=polish(h,q[:76],e,protected=lock)
        assert np.array_equal(q[:,lock],fixed)
        m=re.screen(raw,q,e,w,o)
        row=dict(label='tune'+str(i),metrics=m,passed=passing(m),solver=st,seconds=clock()-tm)
        records.append(row);states.append((q.copy(),w.copy(),o.copy()))
        log('repair',tag=tag,**row)
    best=min(range(len(records)),key=lambda i:(not records[i]['passed'],max(records[i]['metrics']['e1_mHa'],records[i]['metrics']['e2_mHa']),records[i]['metrics']['lambda_eff']))
    q,w,o=states[best]
    out=export(tag,q,e,w,o,'exports')
    m=records[best]['metrics']
    receipt=dict(tag=tag,source=src.stem,source_sha=sha(src),sha256=sha(out),layout=layout,rank=check(q,car,layout),projection=price(len(q),layout,m['lambda_eff']),trial={'mode':'joint continuation'},relax=[],sweeps=[],steps=records,best=records[best],seconds=clock()-tm)
    save('receipts/'+tag+'.wave.json',receipt)
    log('wave',tag=tag,passed=passing(m),seconds=clock()-tm,score=receipt['projection']['score'],**m,**stats())
    flush()
    return out
def fit_wave(p,src,layout,j,spec,tag,seed=4100,allowrelax=True,pt=None):
    new={**layout,j:spec}
    if Path('receipts/'+tag+'.wave.json').exists():
        out=Path('exports/'+tag+'.npz');rec=report(out)
        assert rec['source_sha']==sha(src)
    else:
        if pt is None:pt=scan(p,src,layout,j,[spec],seed)[0]
        q,info=pt
        # Run prefix absorption proactively when a projection already misses the physical gate.
        relax=allowrelax and j>1 and 20.0<info['metrics']['e2_mHa']<35.0
        out,rec=repair(p,src,new,q,tag,info,relax=relax,cycles=1 if relax else 2,iters=110)
    m=rec['best']['metrics']
    if allowrelax and not rec['best']['passed'] and 20<m['e2_mHa']<=22 and j>1 and not done(2670):
        name=tag+'_prefix'
        if Path('receipts/'+name+'.wave.json').exists():
            out=Path('exports/'+name+'.npz');rec=report(out)
        else:
            q=load(out)[0]
            out,rec=repair(p,out,new,q,name,dict(src=out.stem,mode='relax'),relax=True,cycles=1,iters=112)
        m=rec['best']['metrics']
    if not rec['best']['passed'] and m['e2_mHa']<=20 and m['e1_mHa']<23 and not done(2660):
        out=tune(p,out,tag+'_joint',new)
    return out
def begin(p,one,prior,track):
    candidates=[Path('exports/'+x.name.removesuffix('.wave.json')+'.npz') for x in Path('receipts').glob(f't{track}_b14_*.wave.json')]
    winners=[s for s in candidates if success(s)]
    if not winners:
        s=min(candidates,key=lambda s:max(report(s)['best']['metrics']['e1_mHa'],report(s)['best']['metrics']['e2_mHa']))
        winners.append(tune(p,s,s.stem+'_joint',prior(s),185))
    if track==11:
        s=Path('exports/t11_b14_m16_L12_prefix.npz')
        if s in winners:return s
    def order(s):
        v=report(s)
        return (not success(s),v['best']['metrics']['e2_mHa']**2+.32*v['projection']['ccx'][14])
    return min(winners,key=order)

