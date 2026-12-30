# Modified 2026 V7-APEX: release Gram arrays and persist the pair iterations.
# SPDX-License-Identifier: Apache-2.0
"""Project only locally verified base tables. Save an authenticated integer proposal."""
import json,sys
import numpy as np
from physics import Raw,HERE,STEP,digest,savejson,decode,unpack,matched,summary
from transition import derivatives
from grouped import prices1,greedy,bestblock,y_of
from endgame import LogCPU,STEMS
from orientation import planted_shift,canonical,frame
from topology import order_tree
import states,chain

def refine(raw,x,w,tree,meta,log,rounds=20):
    off=planted_shift(76+len(x))[76:]
    T=np.array(meta['labels'][76:],'u2')
    expected=None;stale=0
    for it in range(rounds):
        u,y,e,g,h=derivatives(raw,x^off,w,tree)
        norm=np.vdot(e,e)*1e6
        if expected is not None:assert abs(norm-expected)<1.e-6
        trial,gain,groups=chain.grouped(x,g,h,meta['chains'],T,1.008 if it<6 else 1.0001,split=it%3==2)
        loc,alt=bestblock(x,trial,gain,groups,220)
        q,count,diff=greedy(x^off,loc,alt^off[loc],u,w,tree,y,e)
        x=q^off
        chain.check(x,meta['plans'],76)
        expected=norm+diff*1.e6
        del u,y,e,g,h,trial
        if meta.get('spec','').startswith('pair'):
            np.save(log.path/'payload_progress.npy',x,allow_pickle=False)
        log('greedy',iteration=it,fit_mHa=np.sqrt(norm),edits=count,change_mHa2=diff*1.e6)
        stale=stale+1 if count==0 or abs(diff)<1.e-11 else 0
        if stale>=3:break
    return x

def row_refine(x,H,tree,meta,rounds=16):
    off=planted_shift(len(meta['order']))[:76]
    T=np.array(meta['labels'][:76],'u2')
    rows=decode(x^off,tree)
    er=matched(H,rows)[0];err=np.vdot(er,er)
    stale=0
    for it in range(rounds):
        g,h=prices1(x^off,H,tree)
        trial,gain,groups=chain.grouped(x,g,h,meta['chains'],T,1.005,split=it%2==1)
        loc,alt=bestblock(x,trial,gain,groups,76)
        v=decode(alt^off[loc],tree)
        old=err
        for j,k in enumerate(loc):
            a=rows[k].copy();rows[k]=v[j]
            er=matched(H,rows)[0];f=np.vdot(er,er)
            if f<err-1.e-14:x[k]=alt[j];err=f
            else:rows[k]=a
        stale=stale+1 if err>=old-1.e-12 else 0
        if stale>=2:break
    chain.check(x,meta['plans'],0)
    return x,rows,np.sqrt(err)*1e3

def save_grid(log,x,w,o,tree,meta,raw,tag='projected',**kw):
    chain.check(x,meta['plans'])
    off=planted_shift(len(x))
    q=canonical(x,tree,off)
    u=decode(q[76:],tree)
    y=y_of(u,w)
    e2=np.linalg.norm(y.T@y-raw.M)*1000
    val,_=summary(raw,y,w,o,decode(q[:76],tree))
    sha=states.save(log.path/'grid',tree=tree,x=x,w=w,o=o)
    savejson(log.path/'plans.json',meta)
    info=dict(state=sha,plan_sha256=digest(log.path/'plans.json'),parent=meta['parent'],
                  followers=meta.get('nf',len(meta['plans'])),e2_mHa=e2,initial_estimate=val,tag_name=tag,**kw)
    savejson(log.path/'report.json',info)
    log('done',**info)
    return info

def read_grid(name,source):
    parent=HERE/('submission_'+STEMS[name]+'.npz')
    prev=HERE/'runs'/name/source
    report=json.loads((prev/'report.json').read_text())
    assert digest(prev/'grid'/'state.json')==report['state']
    assert digest(prev/'plans.json')==report['plan_sha256']
    meta=json.loads((prev/'plans.json').read_text())
    assert digest(parent)==meta['parent']==report['parent']
    p=states.read(prev/'grid')
    chain.check(p['x'],meta['plans'])
    return p['x'],p['w'],p['o'],p['tree'],meta

def search(raw,name,nf,seed,k=6,style=0,steps=6,tries=2,greedy_steps=12,weight_pct=45):
    path=HERE/('submission_'+STEMS[name]+'.npz')
    receipt=json.loads(path.with_suffix('.official.json').read_text())
    assert receipt['gate'] and receipt['archive_sha256']==digest(path)
    label=f'p{nf}k{k}s{seed}v{style}'
    log=LogCPU(HERE/'runs'/name/label)
    z=dict(np.load(path,allow_pickle=False));w=z['W'];o=z['H2_I']-w.sum(1)
    edges=z['tree_edges'];q=z['angle_words']
    u=decode(q[76:],edges)
    chains=chain.make_book(nf,seed,k,style)
    order,stats=order_tree(u,w,edges,chains,seed)
    tree=edges[order];q=q[:,order].copy()
    assert np.max(abs(decode(q,tree)-decode(z['angle_words'],edges)))<1.e-13
    u,y,e,g,h=derivatives(raw,q[76:],w,tree)
    del e
    H=raw.base-unpack(o.ravel()@y)
    g1,h1=prices1(q[:76],H,tree)
    del u,y
    log('topology',shape=w.shape,stats=stats,chains=chains,order=order)
    x,ww,meta=chain.design(q,np.vstack((g1,g)),np.vstack((h1,h)),tree,w,chains,seed,
                              rounds=steps,tries=tries,weight1=weight_pct*.01,log=log)
    meta.update(parent=digest(path),edge_order=order.tolist(),topology=stats)
    off=planted_shift(len(x))
    y=y_of(decode((x^off)[76:],tree),ww)
    e0=1000*np.linalg.norm(y.T@y-raw.M)
    log('projection',followers=nf,e2_mHa=e0,matching=meta['trace'])
    del g,h,y
    x[76:]=refine(raw,x[76:],ww,tree,meta,log,rounds=greedy_steps)
    return save_grid(log,x,ww,o,tree,meta,raw,initial_mHa=e0,stage_name=label)

if __name__=='__main__':
    raw=Raw();raw.dual()
    for spec in sys.argv[2:]:search(raw,sys.argv[1],*map(int,spec.split('/')))
    assert 'torch' not in sys.modules


