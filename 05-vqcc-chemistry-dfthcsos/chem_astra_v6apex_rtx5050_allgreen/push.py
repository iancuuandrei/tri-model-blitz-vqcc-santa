# SPDX-License-Identifier: Apache-2.0
"""Physical projector correction followed by fixed-H null-space and L1 polishing."""
from fine import *
from parallel_fit import solve as axis
from physics import layout
import states

def finish(raw,name,source,label,rounds=15,attempts=4,extra=0):
    root=HERE/'runs'/name
    info=json.loads((root/source/'report.json').read_text())
    x,w,o,tree,meta=read_grid(name,source)
    log=LogCPU(root/label)
    log('start',source=source,input_sha256=digest(root/source/'report.json'),shape=w.shape)
    tie=layout(*w.shape[:2])
    if rounds:x[76:]=refine(raw,x[76:],w,tree,meta,log,rounds=rounds)
    recs=[];metas={}
    with Checks(log) as reader:
        eng=SimpleNamespace(raw=raw,tie=tie,edges=tree,log=log,checks=reader,keep_words=True)
        def add(rec,m):
            recs.append(rec)
            metas[rec['stage']]=m
            savejson(reader.path/rec['stage']/'used.json',m)
            return rec
        def win():return min(recs,key=priority)
        def good():return win()['gate']
        def null(rec,m):
            a=rec['official']
            if a['error_1']>.019985 or a['error_2']>.02095 or a['lambda_eff']>46.9408:return
            cap=46.934985 if a['lambda_eff']<46.93498 else 46.941
            for child in constrained(eng,rec,cap=cap,tag=rec['stage']+'n'):add(child,m)
        first=add(recover_one(eng,meta,x,w,o,'original'),meta)
        if info.get('status')=='joint':
            _,wp,op,tp,mp=read_grid(name,info['source'])
            assert np.array_equal(tp,tree) and mp==meta
            add(recover_one(eng,meta,x,wp,op,'prior'),meta)
        initial=win()
        null(initial,meta)
        for j,kappa in enumerate((.145,.100,.125,.166,.092,.13,.155,.118,.181,.085,.131,.20)[:attempts]):
            if good():break
            rec,m=fresh(eng,meta,x,w,kappa,'fresh'+str(j))
            add(rec,m)
            a=rec['official']
            if a['error_1']<.01993 and a['lambda_eff']<46.938:
                null(rec,m)
                if good():break
            mid=add(improve(eng,m,read_candidate(eng,rec),'s'+str(j),46.93635,.01926,.004),m)
            v=mid['official']
            if v['error_1']<.01995:
                null(mid,m)
                if good() or v['error_2']>.02095:break
            if v['error_1']<=.0260:
                for t,(cap,cut,mu,reg) in enumerate(((46.9356,.01962,.002,.45),(46.9353,.01948,.0005,.16))):
                    b=axis(eng,m,read_candidate(eng,mid),'ax'+str(j)+'x'+str(t),cap,cut,mu,reg)
                    add(b,m)
                    if b['official']['error_1']<=.019985:
                        null(b,m)
                        break
            if a['error_2']>.0209 and j>0:break
        best=win()
        # Prefer a smaller e2 at the exact cap on a near miss, including the
        # first feasible step before any higher-lambda null-space solution.
        if (extra or not good()) and best['official']['error_1']<.019985 and best['official']['lambda_eff']<46.93497 and best['official']['error_2']<.02050:
            m=metas[best['stage']]
            for child in sharpen(eng,read_candidate(eng,best),cap=46.93498):add(child,m)
        best=win();m=metas[best['stage']]
        fn=release(eng,name,m,best) if admissible(best) else None
        savejson(log.path/'plans.json',m)
        savejson(log.path/'report.json',dict(best=best,source=source,archive=fn,followers=len(m['plans'])))
        log('done',published=fn,metrics=best['official'])
if __name__=='__main__':
    raw=Raw();raw.dual()
    for arg in sys.argv[2:]:
        source,label,*args=arg.split('/')
        finish(raw,sys.argv[1],source,label,*map(int,args))
    assert 'torch' not in sys.modules
