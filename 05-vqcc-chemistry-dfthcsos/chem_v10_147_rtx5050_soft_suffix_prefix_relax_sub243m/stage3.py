# SPDX-License-Identifier: Apache-2.0
"""Final fixed-grid refinement. Changing weights cannot affect a loader."""
from deep142 import *
def polish_final(src,prior,tag,n=165):
    tm=clock()
    q,e,w,o=load(src)
    raw=re.rawmodel(e)
    u=co.decode(q[76:],e).reshape(*w.shape[:2],76)
    layout=prior(src)
    lock=mask(layout);car=alg.make_car5_rows(len(q));fixed=q[:,lock].copy()
    check(q,car,layout)
    records=[];states=[]
    for i,(eta,alpha,cut) in enumerate([(1.2e-6,18.,.01963),(3e-7,25.,.01962),(1e-7,35.,.0196),(3e-6,23.,.01983),(6e-6,35.,.01983)]):
        if done(2820):break
        y=co.tensor(u,w)
        w,o=co.gap_retract(raw,y,w,o)
        w,o=co.rotate(w,o,120)
        y=co.tensor(u,w)
        h=raw.base-co.unpack(o.ravel()@y)
        q[:76],r,err=polish(h,q[:76],e,protected=lock)
        o=co.absorb_one(raw,y,w,o,r,cut=.01945)
        w,o=co.gap_retract(raw,y,w,o)
        w,o,st=co.fit(raw,q,w,o,n,alpha,eta,cut)
        y=co.tensor(u,w)
        h=raw.base-co.unpack(o.ravel()@y)
        q[:76],_,_=polish(h,q[:76],e,protected=lock)
        assert np.array_equal(q[:,lock],fixed)
        m=re.screen(raw,q,e,w,o)
        row=dict(label='lambda'+str(i),metrics=m,passed=passing(m),solver=st,seconds=clock()-tm)
        records.append(row);states.append((q.copy(),w.copy(),o.copy()))
        log('repair',tag=tag,**row)
    if not records:return
    top=min(range(len(records)),key=lambda i:(not records[i]['passed'],max(0.,max(records[i]['metrics']['e1_mHa'],records[i]['metrics']['e2_mHa'])-20.),records[i]['metrics']['lambda_eff']))
    q,w,o=states[top]
    out=export(tag,q,e,w,o,'exports')
    m=records[top]['metrics']
    receipt=dict(tag=tag,source=src.stem,source_sha=sha(src),sha256=sha(out),layout=layout,rank=check(q,car,layout),projection=price(len(q),layout,m['lambda_eff']),trial={'mode':'lambda continuation'},relax=[],sweeps=[],steps=records,best=records[top],seconds=clock()-tm)
    save('receipts/'+tag+'.wave.json',receipt)
    log('wave',tag=tag,passed=passing(m),seconds=clock()-tm,score=receipt['projection']['score'],**m,**stats())
    flush()
def run_stage(p,one,prior):
    activate()
    from bounded142 import rescue
    rescue(p,prior)
    for track in (12,11):
        if done(2720):break
        top=best(track)
        options=[]
        for path in Path('receipts').glob('*.wave.json'):
            row=json.loads(path.read_text())
            if row['projection']['ccx'][0]!=(286.5 if track==11 else 276.5):continue
            if row['best']['passed'] or row['projection']['total']>report(top)['projection']['total']:continue
            m=row['best']['metrics']
            if m['e1_mHa']<20.8 and m['e2_mHa']<20.25:
                options.append((row['projection']['total'],max(m['e1_mHa'],m['e2_mHa']),row['tag']))
        if options:polish_final(Path('exports/'+min(options)[2]+'.npz'),prior,f'z{track}_rescue',170)
    for track in (12,11):
        if done(2800):break
        polish_final(best(track),prior,f'z{track}_polish',135)
    Path('halt').write_text('Budgeted search completed. Release the accelerator before CPU replay.\n')


