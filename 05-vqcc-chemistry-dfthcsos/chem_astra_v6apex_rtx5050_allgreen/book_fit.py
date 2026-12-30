# SPDX-License-Identifier: Apache-2.0
"""Make a local V5 hard book before later recovery and independent audit."""
from working_set import limit_rss,peak_rss
limit_rss(358)
from transition import (sys,np,HERE,json,Raw,STEMS,digest,decode,ordered,N,unpack,
                        prices1,y_of,design,refine,derivatives,LogCPU,savejson,check)
from screen_books import exact
import states

def fit(name,num,seed,raw,checks=6):
    path=HERE/('submission_'+STEMS[name]+'.npz')
    receipt=json.loads(path.with_suffix('.json').read_text())
    assert receipt['gate'] and receipt['archive_sha256']==digest(path)
    log=LogCPU(HERE/'runs'/name/f'fit{num}r{checks}s{seed}')
    z=dict(np.load(path,allow_pickle=False));w=z['W'];o=z['H2_I']-w.sum(1)
    edges=z['tree_edges'];q=z['angle_words']
    u=decode(q[N:],edges)
    order,stiff=ordered(u,w,edges,num,seed)
    tree=edges[order];q=q[:,order].copy()
    assert np.max(abs(decode(q,tree)-decode(z['angle_words'],edges)))<1.e-13
    u,y,e,g,h=derivatives(raw,q[N:],w,tree)
    del e
    H=raw.base-unpack(o.ravel()@y)
    g1,h1=prices1(q[:N],H,tree)
    new,ww,meta=design(q,np.vstack((g1,g)),np.vstack((h1,h)),w,num,seed,checks)
    meta.update(parent=digest(path),edge_order=order,stiffness=stiff)
    e0=exact(y_of(decode(new[N:],tree),ww),raw.M)
    log('projection',batches=[p['batch'] for p in meta['plans']],trace=meta['trace'],stiffness=stiff,e2_mHa=e0)
    del u,y,g,h
    qp=refine(raw,new[N:],ww,tree,meta['plans'],log,rounds=42)
    check(np.vstack((new[:N],qp)),meta['plans'],0)
    e1=exact(y_of(decode(qp,tree),ww),raw.M)
    state=states.save(log.path/'grid',tree=tree,w=ww,o=o,one=new[:N],init=new[N:],q=qp)
    savejson(log.path/'plans.json',meta)
    info=dict(state=state,plan_sha256=digest(log.path/'plans.json'),parent=digest(path),n=num,seed=seed,
              checks=checks,start_mHa=e0,polished_mHa=e1,peak_bytes=peak_rss())
    savejson(log.path/'report.json',info)
    log('done',**info)
if __name__=='__main__':
    raw=Raw();raw.dual()
    for spec in sys.argv[2:]:
        n,seed,*ks=map(int,spec.split('/'))
        fit(sys.argv[1],n,seed,raw,checks=ks[0] if ks else 6)
    assert 'torch' not in sys.modules
