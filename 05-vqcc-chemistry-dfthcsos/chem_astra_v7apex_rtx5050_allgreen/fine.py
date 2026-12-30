# Modified 2026 V7-APEX: match independent pairs above the original trellis size.
# SPDX-License-Identifier: Apache-2.0
"""One-body recovery with the four full one-body high labels free.
The mixed bank spanning 64..79 is never touched. Keep row order within sectors.
"""
from restore import *
from offset_fit import improve
import copy
from orientation import SEED
def rematch_one(grid,H,tree,meta):
    if meta['chains'][0]['k']>10:
        from pair83 import one_pair_match
        return one_pair_match(grid,H,tree,meta)
    one=copy.deepcopy(meta)
    g,h=prices1(grid,H,tree)
    T=np.array(meta['labels'][:76],'u2',order='C')
    blocks=chain.price_blocks(grid,g,h,tree,one['chains'],127)
    head,m,k=chain.envelope(one['chains'])
    rng=np.random.default_rng(meta['seed'])
    n=76;S=1<<k
    mat=np.empty((76,S),'f8')
    ar=np.arange(S)
    prev=1.e50
    for it in range(7):
        total,take,picked=chain.assignment(blocks,T,one['chains'])
        assert total<=prev+1.e-10
        if it>=6 or total==prev:break
        prev=total
        for ch in one['chains']:
            lo,hi=ch['start']-head,ch['stop']-head
            for j in rng.permutation(np.arange(lo,hi)):
                chain.dll.tag_costs(n,m,S,lo,hi,int(j),picked.ctypes.data,T.ctypes.data,mat.ctypes.data)
                xyz=mat[:64].reshape(4,16,S)
                low=T[:16,j]^T[0,j]
                byhigh=sum(xyz[:,i,ar^f] for i,f in enumerate(low))
                T[:64,j]=(byhigh.argmin(1)[:,None]^low[None,:]).ravel()
    tags=np.array(meta['labels'],'u2')
    tags[:76]=T
    one['labels']=tags.tolist()
    one['plans']=chain.plans_of(one['chains'],tags)
    one['one_refit_order']=take.tolist()
    off=planted_shift(len(meta['order']))[:76]
    post,d,_=frame(grid[take],tree,off)
    x,_,_=chain.project(post^off,d*g[take],h[take],one['chains'],T,floor=.02)
    chain.check(x,one['plans'])
    return x,one

def fresh(eng,meta,x,w,kappa,tag):
    tree=eng.edges;raw=eng.raw
    off=planted_shift(len(x))
    q=canonical(x,tree,off)
    u=decode(q[76:],tree)
    y=y_of(u,w)
    o0,_=raw.offsets(y,w,steps=2500)
    o=soften(raw,y,o0,kappa)
    wh,oh=gap_retract(raw,y,w,o)
    yh=y_of(u,wh)
    H=raw.base-unpack(oh.ravel()@yh)
    grid=one_grid(H,tree,share=.068 if kappa!=.10 else .057,inner=55)
    grid,_,_=polish_one(H,grid,tree,rounds=10)
    grid=gauge(grid,tree)[0]
    one,m=rematch_one(grid,H,tree,meta)
    xx=np.vstack((one,x[76:]))
    rec=recover_one(eng,m,xx,wh,oh,tag)
    return rec,m

def finish_fit(raw,name,source,label,rounds=10,attempts=4,force=0):
    root=HERE/'runs'/name
    info=json.loads((root/source/'report.json').read_text())
    x,w,o,tree,meta=read_grid(name,source)
    log=LogCPU(root/label)
    log('start',source=source,input_sha256=digest(root/source/'report.json'),shape=w.shape)
    tie=np.arange(w.shape[0]*w.shape[1]).reshape(w.shape[:2])
    if rounds:x[76:]=refine(raw,x[76:],w,tree,meta,log,rounds=rounds)
    recs=[];metas={}
    with Checks(log) as reader:
        eng=SimpleNamespace(raw=raw,tie=tie,edges=tree,log=log,checks=reader,keep_words=True)
        def add(rec,m):
            recs.append(rec)
            metas[rec['stage']]=m
            if rec['official']['error_1']<=.0201:
                savejson(reader.path/rec['stage']/'used.json',m)
            return rec
        def win():return min(recs,key=priority)
        def good():return win()['gate']
        def null(rec,m):
            a=rec['official']
            if a['error_1']>.019985 or a['error_2']>.02070 or a['lambda_eff']>46.9408:return
            cap=46.934985 if a['lambda_eff']<46.93498 else 46.941
            for child in constrained(eng,rec,cap=cap,tag=rec['stage']+'n'):add(child,m)
        first=add(recover_one(eng,meta,x,w,o,'original'),meta)
        if info.get('status')=='joint':
            _,wp,op,tp,mp=read_grid(name,info['source'])
            assert np.array_equal(tp,tree) and mp==meta
            add(recover_one(eng,meta,x,wp,op,'prior'),meta)
        initial=win()
        null(initial,meta)
        for j,kappa in enumerate((.145,.10,.155,.118,.181,.085,.131,.20,.060,.162)[:attempts]):
            if good():break
            rec,m=fresh(eng,meta,x,w,kappa,'fresh'+str(j))
            add(rec,m);null(rec,m)
            if good():break
            a=rec['official']
            if a['error_2']>.02090 and j>0:break
            if a['error_1']<.0228 and a['lambda_eff']<46.952:
                for t,(cap,cut,mu) in enumerate(((46.9364,.01933,.005),(46.9371,.01925,.0005))):
                    b=improve(eng,m,read_candidate(eng,rec),'s'+str(j)+'x'+str(t),cap,cut,mu)
                    add(b,m);null(b,m)
                    if good():break
        best=win()
        if (force or not good()) and best['official']['error_1']<.019985 and best['official']['lambda_eff']<46.93497 and best['official']['error_2']<.02032:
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
        finish_fit(raw,sys.argv[1],source,label,*map(int,args))
    assert 'torch' not in sys.modules

