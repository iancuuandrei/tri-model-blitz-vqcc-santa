# SPDX-License-Identifier: Apache-2.0
"""Recover offsets and one-body rows. Retain all six-check identities."""
from transition import (sys,np,HERE,json,Raw,STEMS,digest,decode,ordered,N,unpack,
                        prices1,y_of,design,refine,derivatives,LogCPU,savejson,check,
                        Checks,SimpleNamespace,one_repair,absorb_one,active_offsets,rotate,
                        gap_retract,rank,recover,constrained,finish)
from working_set import limit_rss
from physics import summary
import states

def incumbent(eng,q,w,one,o,plans,tag):
    """Refine the parent's projected one-body rows before trying a new chart."""
    u=decode(q,eng.edges)
    y=y_of(u,w)
    wh,oh=gap_retract(eng.raw,y,w,o)
    yh=y_of(u,wh)
    H=eng.raw.base-unpack(oh.ravel()@yh)
    q1,rows,err=one_repair(one.copy(),H,eng.edges,plans,rounds=20)
    if err>19.65:
        oh=absorb_one(eng.raw,yh,wh,oh,rows,cut=.01950)
    oh=active_offsets(eng.raw,yh,wh,oh,rows,cut=.01962)
    wf,of=gap_retract(eng.raw,yh,wh,oh)
    wf,of=rotate(wf,of,iters=230)
    check(np.vstack((q1,q)),plans,0)
    return eng.checks.trial(eng,tag,q,wf,q1,of)

def run(raw,name,source,label):
    assert name.isalnum() and source.isalnum() and label.isalnum()
    prev=HERE/'runs'/name/source
    parent=HERE/('submission_'+STEMS[name]+'.npz')
    report=json.loads((prev/'report.json').read_text())
    assert digest(prev/'grid'/'state.json')==report['state']
    assert digest(prev/'plans.json')==report['plan_sha256']
    meta=json.loads((prev/'plans.json').read_text())
    assert digest(parent)==meta['parent']==report['parent']
    p=states.read(prev/'grid')
    tree,w,o,one,init,q=(p[k] for k in ('tree','w','o','one','init','q'))
    plans=meta['plans']
    check(np.vstack((one,q)),plans,0)
    tie=np.arange(w.shape[0]*w.shape[1]).reshape(w.shape[:2])
    log=LogCPU(prev.parent/label)
    log('start',source=source,receipt=digest(prev/'report.json'),shape=w.shape)
    with Checks(log) as reader:
        eng=SimpleNamespace(raw=raw,tie=tie,edges=tree,log=log,checks=reader,keep_words=True)
        recs=[reader.trial(eng,'project',init,w,one,o),reader.trial(eng,'greedy',q,w,one,o)]
        assert abs(1000*recs[1]['official']['error_2']-report['polished_mHa'])<1e-7
        r=incumbent(eng,q,w,one,o,plans,'incumbent')
        recs.append(r)
        if r['official']['lambda_eff']<46.9348 and r['official']['error_2']<.02045:
            recs+=constrained(eng,r,cap=46.93485,tag='incnull')
        best=min(recs,key=rank)
        if not best['gate']:
            recs.append(recover(eng,q,w,plans,'repair'))
            best=min(recs,key=rank)
        if (not best['gate'] and best['official']['error_2']<.0203
                and best['official']['lambda_eff']<46.93497):
            from sharp import sharpen
            from endgame import read_candidate
            recs+=sharpen(eng,read_candidate(eng,best),cap=46.93498)
            best=min(recs,key=rank)
        finish(eng,name,meta,best)
    assert 'torch' not in sys.modules

if __name__=='__main__':
    limit_rss(1250)
    raw=Raw();raw.dual()
    for spec in sys.argv[2:]:run(raw,sys.argv[1],*spec.split('/'))
