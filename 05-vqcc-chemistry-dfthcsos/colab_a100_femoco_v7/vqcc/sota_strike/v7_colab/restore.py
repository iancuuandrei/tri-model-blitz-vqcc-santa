# Modified 2026 V7-APEX: use the strict requested cap in both frames.
# SPDX-License-Identifier: Apache-2.0
"""Preserve all post-sign constraints during one-body, fixed-gap, and null-space fits."""
import os,sys,json,shutil
import numpy as np
from types import SimpleNamespace
from physics import (Raw,HERE,STEP,digest,savejson,decode,unpack,matched,summary,Checks,
                  gap_retract,rotate,active_offsets,absorb_one,one_grid,polish_one,soften,gauge)
from endgame import LogCPU,read_candidate,constrained
from grouped import prices1,y_of
from orientation import planted_shift,canonical,frame
from cotrain import row_refine,refine,read_grid
from certify import verify_release
from sharp import sharpen
import chain

def admissible(rec,cut=.020):
    v=rec['official']
    return rec['gate'] and v['lambda_eff']<=46.935 and max(v['error_1'],v['error_2'])<=cut
def priority(rec):
    a=rec['official']
    return (not rec['gate'],not admissible(rec),not admissible(rec,.020),
            a['error_1']>.01998 or a['lambda_eff']>46.935,a['error_2'],a['lambda_eff'],a['error_1'])

def recover_one(eng,meta,x,w,o,tag,kappa=None):
    raw=eng.raw;tree=eng.edges
    off=planted_shift(len(x))
    q=canonical(x,tree,off)
    u=decode(q[76:],tree)
    y=y_of(u,w)
    if kappa is not None:
        o0,_=raw.offsets(y,w,steps=2500)
        o=soften(raw,y,o0,kappa)
    wh,oh=gap_retract(raw,y,w,o)
    yh=y_of(u,wh)
    H=raw.base-unpack(oh.ravel()@yh)
    one=x[:76].copy()
    if kappa is not None:
        # Keep the one-body slots and check labels. Permuting these 76 rows
        # never crosses into a two-body group.
        grid=one_grid(H,tree,share=.068,inner=55)
        grid,_,_=polish_one(H,grid,tree,rounds=10)
        grid=gauge(grid,tree)[0]
        g,h=prices1(grid,H,tree)
        T=np.asarray(meta['labels'][:76],'u2',order='C')
        blocks=chain.price_blocks(grid,g,h,tree,meta['chains'],w.shape[1])
        _,take,_=chain.assignment(blocks,T,meta['chains'])
        post,d,_=frame(grid[take],tree,off[:76])
        one,_,_=chain.project(post^off[:76],d*g[take],h[take],meta['chains'],T,floor=.02)
    one,rows,e1=row_refine(one,H,tree,meta,rounds=18)
    eng.log('initial_one',phase=tag,e1_mHa=e1)
    if e1>19.38:oh=absorb_one(raw,yh,wh,oh,rows,cut=.01938)
    oh=active_offsets(raw,yh,wh,oh,rows,cut=.01950)
    wf,of=gap_retract(raw,yh,wh,oh)
    wf,of=rotate(wf,of,iters=230)
    H=raw.base-unpack(of.ravel()@y_of(u,wf))
    one,rows,_=row_refine(one,H,tree,meta,rounds=10)
    chain.check(np.vstack([one,x[76:]]),meta['plans'])
    q1=canonical(one,tree,off[:76])
    return eng.checks.trial(eng,tag,q[76:],wf,q1,of)

def release(eng,name,meta,best):
    assert admissible(best)
    src=eng.checks.path/best['stage']/best['archive']
    assert digest(src)==best['archive_sha256']
    label=name+'_'+'_'.join(map(str,best['shape']))+'_f'+str(len(meta['plans'])).zfill(2)+'_'+eng.log.path.name
    dst=HERE/('submission_'+label+'.npz')
    assert not dst.exists()
    with np.load(src,allow_pickle=False) as z:
        a=z['angle_words'];tree=z['tree_edges']
    post=frame(a,tree,planted_shift(len(a)))[0]
    chain.check(post,meta['plans'])
    shutil.copyfile(src,dst)
    savejson(dst.with_suffix('.json'),dict(best,archive=dst.name,source=str(src.relative_to(HERE))))
    savejson(dst.with_suffix('.constraints.json'),dict(meta,sha256=digest(dst)))
    # Reopen the public archive in the live, independent CPU process.
    v=best['official']
    rr=eng.checks.verify(dst,dict(e1_mHa=v['error_1']*1000,e2_mHa=v['error_2']*1000,
                        **{k:v[k] for k in ('Lambda','E_gap','lambda_eff')}))
    verify_release(dst,rec=rr)
    return dst.name

def run(raw,name,source,suffix='',rounds=10,full=0):
    path=HERE/'runs'/name/source
    info=json.loads((path/'report.json').read_text())
    x,w,o,tree,meta=read_grid(name,source)
    log=LogCPU(path.parent/('r'+source+suffix))
    log('start',source=source,input_sha256=digest(path/'report.json'),shape=w.shape)
    tie=np.arange(w.shape[0]*w.shape[1]).reshape(w.shape[:2])
    if rounds:x[76:]=refine(raw,x[76:],w,tree,meta,log,rounds=rounds)
    with Checks(log) as reader:
        eng=SimpleNamespace(raw=raw,tie=tie,edges=tree,log=log,checks=reader,keep_words=True)
        recs=[recover_one(eng,meta,x,w,o,'original')]
        if info.get('status')=='joint':
            _,wp,op,tp,mp=read_grid(name,info['source'])
            assert np.array_equal(tp,tree) and mp==meta
            recs.append(recover_one(eng,meta,x,wp,op,'prior'))
        best=min(recs,key=priority)
        if not best['gate'] and best['official']['error_2']<.0215 and (
                best['official']['error_1']>.01995 or best['official']['lambda_eff']>46.93497):
            for j,kappa in enumerate((.083,.155,.235,.055,.032,.125)):
                recs.append(recover_one(eng,meta,x,w,o,'fresh'+str(j),kappa))
                best=min(recs,key=priority)
                if best['gate'] or (best['official']['error_1']<.01995 and best['official']['lambda_eff']<46.93485):break
                if not full and j>=2:break
        best=min(recs,key=priority)
        if best['official']['lambda_eff']<46.93497 and best['official']['error_2']<.02065:
            recs.extend(constrained(eng,best,cap=46.93498,tag='null'))
        best=min(recs,key=priority)
        if (full or not best['gate']) and best['official']['lambda_eff']<46.93497 and best['official']['error_2']<.02038:
            recs.extend(sharpen(eng,read_candidate(eng,best),cap=46.93498))
        best=min(recs,key=priority)
        published=release(eng,name,meta,best) if admissible(best) else None
        savejson(log.path/'report.json',dict(best=best,source=source,archive=published,followers=len(meta['plans'])))
        log('done',published=published,metrics=best['official'])
if __name__=='__main__':
    raw=Raw();raw.dual()
    for spec in sys.argv[2:]:
        source,*args=spec.split('/')
        run(raw,sys.argv[1],source,args[0] if args else '',*map(int,args[1:]))
    assert 'torch' not in sys.modules
