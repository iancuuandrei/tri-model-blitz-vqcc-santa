# SPDX-License-Identifier: Apache-2.0
"""Combine the independent one-body labels with the exact two-sector gradient."""
from coupled import *
from fine import fresh
from parallel_fit import solve as axis
from offset_fit import improve
from orientation import planted_shift,canonical,frame
from cotrain import row_refine

def base_engine(raw,w,tree,log,reader):
    return SimpleNamespace(raw=raw,tie=layout(*w.shape[:2]),edges=tree,log=log,checks=reader,keep_words=True)

def tune(raw,name,source,candidate,label):
    root=HERE/'runs'/name
    prev=root/source
    info=json.loads((prev/'report.json').read_text())
    path=prev/'candidates'/candidate/'candidate.npz'
    assert digest(path)==json.loads((path.parent/'dfthc_math.json').read_text())['archive_sha256']
    meta=rederive(path,json.loads((root/info['source']/'plans.json').read_text()))
    state=dict(np.load(path,allow_pickle=False))
    log=LogCPU(root/label)
    log('start',source=source,candidate=candidate,input_hash=digest(path))
    with Checks(log) as reader:
        eng=base_engine(raw,state['W'],state['tree_edges'],log,reader)
        recs=Coupled(raw,state).optimize(eng,'refit',[(6.,.01951,2.4e-6,5.e-6,280),(11.,.01961,2.15e-6,3.e-6,300)])
        best=min(recs,key=priority)
        fn=release(eng,name,meta,best) if admissible(best) else None
        savejson(log.path/'plans.json',meta)
        savejson(log.path/'report.json',dict(best=best,source=info['source'],archive=fn,followers=len(meta['plans'])))
        log('done',published=fn,metrics=best['official'])

def run_grid(raw,name,source,label,more=25,count=4,cycles=2):
    root=HERE/'runs'/name
    x,w,o,tree,meta=read_grid(name,source)
    log=LogCPU(root/label)
    log('start',source=source,input_hash=digest(root/source/'report.json'))
    off=planted_shift(len(x))
    if more:x[76:]=refine(raw,x[76:],w,tree,meta,log,rounds=more)
    recs=[];metas={}
    with Checks(log) as reader:
        eng=base_engine(raw,w,tree,log,reader)
        def add(a,m):
            recs.append(a);metas[a['stage']]=m
            savejson(reader.path/a['stage']/'used.json',m)
            return a
        def penalty(rec):
            v=rec['official']
            return (1000*v['error_2']+3.*max(0.,1000*v['error_1']-19.85)+35.*max(0.,v['lambda_eff']-46.9348))
        def top():
            return min(recs,key=lambda rec:(not rec['gate'],not admissible(rec),penalty(rec)))
        seeds=[]
        for j,kappa in enumerate((.145,.100,.125,.166,.185,.080,.155,.20,.112,.135,.17,.22)[:count]):
            rec,m=fresh(eng,meta,x,w,kappa,'fresh'+str(j))
            add(rec,m)
            mid=add(improve(eng,m,read_candidate(eng,rec),'s'+str(j),46.93630,.01924,.004),m)
            if mid['official']['error_1']>.028:continue
            av=add(axis(eng,m,read_candidate(eng,mid),'a'+str(j),46.9354,.01933,.0006,.18),m)
            seeds.append(av)
            if av['official']['error_1']<.0198 and j>=1:break
        seeds=sorted(seeds or recs,key=lambda rec:rec['official']['error_1']+max(0.,rec['official']['error_2']-.020)*.1)
        for i,seed in enumerate(seeds[:2]):
            m=metas[seed['stage']]
            start=read_candidate(eng,seed)
            for rec in Coupled(raw,start).optimize(eng,'opt'+str(i)+'x',
                           [(2.8,.01951,2.1e-6,6.e-6,330),(9.,.01955,1.9e-6,4.e-6,380),(14.,.01960,1.5e-6,3.e-6,300)]):
                add(rec,m)
            if top()['gate'] or (i==0 and top()['official']['error_1']<.01995 and top()['official']['lambda_eff']<46.935):break
        for it in range(cycles):
            best=top()
            if best['gate']:break
            m=metas[best['stage']]
            state=read_candidate(eng,best)
            q=state['angle_words'];w=state['W'];o=state['H2_I']-w.sum(1)
            x=frame(q,tree,off)[0]^off
            x[76:]=refine(raw,x[76:],w,tree,m,log,rounds=15)
            H=raw.base-unpack(o.ravel()@y_of(decode((x^off)[76:],tree),w))
            x[:76],_,_=row_refine(x[:76],H,tree,m,rounds=16)
            q=canonical(x,tree,off)
            state.update(angle_words=q,U=decode(q[76:],tree).reshape(*w.shape[:2],76))
            for rec in Coupled(raw,state).optimize(eng,'cycle'+str(it)+'x',
                          [(4.5,.01955,2.e-6,4.e-6,265),(11.,.01961,1.7e-6,2.e-6,325)]):
                add(rec,m)
        best=top();m=metas[best['stage']]
        fn=release(eng,name,m,best) if admissible(best) else None
        savejson(log.path/'plans.json',m)
        savejson(log.path/'report.json',dict(best=best,source=source,archive=fn,followers=len(m['plans'])))
        log('done',published=fn,metrics=best['official'])
if __name__=='__main__':
    raw=Raw();raw.dual()
    if sys.argv[1]=='tune':tune(raw,*sys.argv[2:])
    else:
        for spec in sys.argv[2:]:
            source,label,*args=spec.split('/')
            run_grid(raw,sys.argv[1],source,label,*map(int,args))
    assert 'torch' not in sys.modules
