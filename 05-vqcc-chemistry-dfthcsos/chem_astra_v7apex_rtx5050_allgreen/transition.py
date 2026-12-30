# Modified 2026 V7-APEX: subtract the target in place.
# SPDX-License-Identifier: Apache-2.0
"""Concentrated checks using the #72 trellis. Fit the actual 4+7 geometry."""
import sys
import numpy as np
from physics import (Raw,HERE,STEP,N,json,digest,savejson,decode,chart_gradient,
                     unpack,summary,clock,soften,gap_retract,rotate,one_grid,
                     polish_one,absorb_one,active_offsets,gauge,Checks)
from endgame import LogCPU,STEMS,publish,rank,constrained
from types import SimpleNamespace
from order import ordered
from grouped import check,trial_groups,bestblock,greedy,one_repair,y_of,prices1
from codes import masks,separated,solve,targets,assignment,search_assignment
from scoreboard import batches
from working_set import limit_rss

def labels(price,low,rounds=3):
    """Exact block descent on G and L, including the final, incomplete bank."""
    n,s=price.shape
    ar=np.arange(s)
    v=np.zeros(((n+15)//16*16,s))
    v[:n]=price
    v=v.reshape(-1,16,s)
    for it in range(rounds):
        mat=sum(v[:,j,ar^b] for j,b in enumerate(low))
        high=mat.argmin(1)
        if it+1==rounds:break
        score=np.zeros((16,s))
        for i,b in enumerate(high): score+=v[i][:,ar^b]
        low=score.argmin(1)
        low^=low[0].copy()
    return (high[:,None]^low[None,:]).ravel()[:n].astype('u2')

def derivatives(raw,q,w,tree):
    u=decode(q,tree)
    y=y_of(u,w)
    r,b,c=w.shape
    err=y.T@y;err-=raw.target
    gy=(y@err).reshape(r,c,-1)
    grad=np.empty((len(q),N));mass=np.empty(len(q))
    for j in range(r):
        sl=slice(b*j,b*j+b)
        a=w[j]@y[c*j:c*j+c];mass[sl]=(a*a).sum(1)
        grad[sl]=2*(unpack(w[j]@gy[j])@u[sl,:,None])[:,:,0]
    g,amp=chart_gradient(q,tree,grad)
    return u,y,err,g/STEP,mass[:,None]*amp**2

def design(q,g,h,w,num,seed,checks=6):
    """Disjoint pairs 3/4, 5/6, ..., 13/14. Protect batches 0..2."""
    assert 1<=num<=6 and checks in (6,7,8)
    r,b,c=w.shape
    a=np.arange(len(q))
    P=[]
    for k in (4,6,8,10,12,14):
        if seed>=9000 and k<16-2*num:continue
        idx=list(range(5*k-5,5*k+5))
        best=None
        for trial in range(7 if seed>=10000 else 5):
            mat=masks(checks,seed+57*k+trial,mode=trial%3)
            if seed>=10000 and checks==6:mat=separated(seed+57*k+trial)
            # Every one of the requested checks must be independent.
            from resources import rank as binary_rank
            if binary_rank([int(v) for v in mat[:5].flat])!=checks:continue
            val=solve(q[:,idx],g[:,idx],h[:,idx],mat,checks,radius=63)
            val[:76]*=.43
            z=val.mean(1)
            merit=np.sort(z)[:int(.89*len(z))].sum()+.025*z.sum()
            if best is None or merit<best[0]: best=merit,mat,val
        P.append(dict(idx=idx,P=best[1],cost=best[2],k=checks,batch=k,merit=best[0]))
    P=sorted(P,key=lambda p:p['merit'])[:num]
    pack=[dict(cost=p['cost'][76:],k=p['k']) for p in P]
    _,second,ms=search_assignment(pack,76,b,r*b,seed,tries=7)
    order=np.r_[np.arange(N),second+N]
    tags=[targets(a,t) for t in ms]
    trace=[]
    for it in range(8):
        for j,p in enumerate(P):
            tags[j]=labels(p['cost'][order],tags[j][:16]^tags[j][0])
        bills=[];perm=[]
        for start,size,block in [(0,N,N),(N,r*b,b)]:
            pos=np.arange(start,start+size)
            target=pos.reshape(-1,block).repeat(block,axis=0)
            price=sum(p['cost'][pos[:,None],t[target]] for p,t in zip(P,tags))
            cost,take=assignment(price,block)
            bills.append(cost*4.e6*STEP**2)
            perm.append(take+start)
        order=np.concatenate(perm)
        trace.append(bills)
    assert np.all(np.diff(np.array(trace).sum(1))<=1.e-9)
    assert np.array_equal((order[76:]-76)//b,np.arange(r*b)//b)
    assert np.array_equal(np.sort(order),a)
    plans=[];out=q[order].copy()
    for p,t in zip(P,tags):
        idx=p['idx']
        assert not np.any(t^t[a//16*16]^t[a%16]^t[0])
        out[:,idx],_=solve(q[order[:,None],idx],g[order[:,None],idx],h[order[:,None],idx],
                         p['P'],p['k'],t,63)
        plans.append(dict(idx=idx,k=p['k'],batch=p['batch'],P=p['P'],labels=t,G=t[::16],L=t[:16]^t[0]))
    check(out,plans,0)
    ww=w.reshape(-1,c)[order[N:]-N].reshape(w.shape)
    return out,ww,dict(order=order,plans=plans,trace=trace,seed=seed,bank_size=16)

def refine(raw,q,w,tree,plans,log,rounds=45):
    expected=None
    for it in range(rounds+1):
        u,y,e,g,h=derivatives(raw,q,w,tree)
        norm=np.vdot(e,e)*1e6
        if expected is not None:assert abs(norm-expected)<1e-6
        if it==rounds:break
        trial,gain,groups=trial_groups(q,g,h,plans,1.012 if it<7 else 1.0001)
        loc,alt=bestblock(q,trial,gain,groups,235)
        q,count,diff=greedy(q,loc,alt,u,w,tree,y,e)
        check(q,plans,N)
        log('greedy',iteration=it,fit_mHa=np.sqrt(norm),edits=count,change_mHa2=diff*1e6)
        expected=norm+diff*1e6
        if not count or abs(diff)<1.e-11:break
    return q

def recover(eng,q,w,plans,tag):
    """Refit fresh one-body eigenvectors at fixed two-body labels."""
    raw,tree=eng.raw,eng.edges
    u=decode(q,tree)
    y=y_of(u,w)
    o0,_=raw.offsets(y,w,steps=4000)
    recs=[]
    for j,kappa in enumerate((.055,.083,.125,.032,.18,.235)):
        o=soften(raw,y,o0,kappa)
        wh,oh=gap_retract(raw,y,w,o)
        yh=y_of(u,wh)
        H=raw.base-unpack(oh.ravel()@yh)
        one=one_grid(H,tree,share=.068,inner=55)
        one,_,orig=polish_one(H,one,tree,rounds=12)
        one=gauge(one,tree)[0]
        g,h=prices1(one,H,tree)
        cost=np.zeros((N,N))
        for p in plans:
            a=p['idx']
            cost+=solve(one[:,a],g[:,a],h[:,a],np.asarray(p['P']),p['k'],radius=63)[:,p['labels'][:N]]
        order=assignment(cost,N)[1];one=one[order]
        for p in plans:
            a=p['idx']
            one[:,a],_=solve(one[:,a],g[order[:,None],a],h[order[:,None],a],
                              np.asarray(p['P']),p['k'],p['labels'][:N],63)
        one,rows,e1=one_repair(one,H,tree,plans)
        if e1>19.65:oh=absorb_one(raw,yh,wh,oh,rows,cut=.01950)
        oh=active_offsets(raw,yh,wh,oh,rows,cut=.01962)
        wf,of=gap_retract(raw,yh,wh,oh)
        wf,of=rotate(wf,of,iters=160)
        check(np.vstack((one,q)),plans,0)
        rec=eng.checks.trial(eng,tag+str(j),q,wf,one,of)
        recs.append(rec)
        eng.log('recovery',kappa=kappa,original_e1_mHa=orig*1000,projected_e1_mHa=e1,metrics=rec['official'])
        if rec['gate'] or rec['official']['error_2']>.02065:break
    best=min(recs,key=rank)
    if best['official']['error_2']<.02065:
        recs+=constrained(eng,best,cap=46.93485,tag=tag+'null')
    return min(recs,key=rank)

def constraint_file(path,meta):
    npz=dict(np.load(path,allow_pickle=False))
    q=npz['angle_words']
    check(q,meta['plans'],0)
    vals=[p['m'] for p in batches(q,16)]
    assert all(vals[p['batch']]<=30-p['k'] for p in meta['plans'])
    savejson(path.with_suffix('.constraints.json'),dict(meta,sha256=digest(path),m16=vals))

def prepare(name,num,seed=7400,checks=6):
    path=HERE/('submission_'+STEMS[name]+'.npz')
    receipt=json.loads(path.with_suffix('.json').read_text())
    assert receipt['gate'] and receipt['archive_sha256']==digest(path)
    log=LogCPU(HERE/'runs'/name/f'project{num}r{checks}s{seed}')
    raw=Raw();raw.dual()
    z=dict(np.load(path,allow_pickle=False))
    w=z['W'];o=z['H2_I']-w.sum(1)
    assert w.shape==tuple(receipt['shape'])
    edges=z['tree_edges'];q=z['angle_words']
    u=decode(q[N:],edges)
    order,stiff=ordered(u,w,edges,num,seed)
    tree=edges[order];q=q[:,order].copy()
    assert np.max(abs(decode(q,tree)-decode(z['angle_words'],edges)))<1.e-13
    _,y,_,g,h=derivatives(raw,q[N:],w,tree)
    H=raw.base-unpack(o.ravel()@y)
    g1,h1=prices1(q[:N],H,tree)
    new,ww,meta=design(q,np.vstack((g1,g)),np.vstack((h1,h)),w,num,seed,checks)
    meta.update(parent=digest(path),edge_order=order,stiffness=stiff)
    log('projection',batches=[p['batch'] for p in meta['plans']],trace=meta['trace'],stiffness=stiff)
    tie=np.arange(w.shape[0]*w.shape[1]).reshape(w.shape[:2])
    with Checks(log) as reader:
        eng=SimpleNamespace(raw=raw,tie=tie,edges=tree,log=log,checks=reader,keep_words=True)
        initial=reader.trial(eng,'project',new[N:],ww,new[:N],o)
        qp=refine(raw,new[N:],ww,tree,meta['plans'],log)
        rec=reader.trial(eng,'greedy',qp,ww,new[:N],o)
        best=min([initial,rec],key=rank)
        if rec['official']['error_2']<.0215:
            best=min([best,recover(eng,qp,ww,meta['plans'],'repair')],key=rank)
        finish(eng,name,meta,best)
    assert "torch" not in sys.modules

def finish(eng,name,meta,best):
    archive=eng.checks.path/best['stage']/best['archive']
    assert digest(archive)==best['archive_sha256']
    constraint_file(archive,meta)
    if best['gate']:
        label='submission_'+STEMS[name]+'_'+eng.log.path.name+'.npz'
        publish(eng,best,label);constraint_file(HERE/label,meta)
    savejson(eng.log.path/'report.json',dict(best=best,path=str(archive.relative_to(HERE))))
    eng.log('done',gate=best['gate'],metrics=best['official'])

if __name__=='__main__':
    limit_rss(1480)
    prepare(sys.argv[1],*map(int,sys.argv[2:]))

