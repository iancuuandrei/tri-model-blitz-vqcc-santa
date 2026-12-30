# SPDX-License-Identifier: Apache-2.0
"""All-row common permutation on fixed binary split slots, adapting astra_quant's mask search."""
from pathlib import Path
import numpy as np,sys,json,time,os
from sensitivity90 import angles,prices_cpu,carrier,masks
from orientation import protected_tree,sign_certificate,plant,frame,pure
from working_set import peak_rss
import states
STEP=np.pi/64
def recode(e,p):
    reps=p.copy()
    new=np.empty_like(e)
    for k in range(74,-1,-1):
        a,b=e[k]
        new[k]=sorted((reps[a],reps[b]))
        reps[a]=new[k,0]
    assert reps[0]==0 and np.array_equal(sum(masks(new))[:,p],sum(masks(e)))
    assert np.array_equal(sign_certificate(e),sign_certificate(new))
    return new
def evidence(u,e):
    th=angles(u,e)
    q=np.rint(th/STEP).astype('i8')%128
    q=frame(np.vstack([np.zeros((76,75),'u1'),q.astype('u1')]),e,0)[0]
    post,_=plant(q,e)
    return pure(post)
def charge(th,s):
    return s*(th-np.rint(th/STEP)*STEP)**2
def align(u,w,edges,log,seed=711):
    # Score all rows, with a fixed local inverse diagonal in each 600-swap tournament.
    # After an exchange refactor J on its new chart and reject deterioration on either fold.
    rng=np.random.default_rng(seed)
    fold=np.random.default_rng(90711).permutation(len(u))%5
    i,j=np.triu_indices(76,1)
    L,R=masks(edges)
    dL=(L[:,i]-L[:,j]).T
    dR=(R[:,i]-R[:,j]).T
    n,k=np.nonzero((dL!=0)|(dR!=0))
    ind=np.r_[0,np.cumsum(np.bincount(n))]
    sq=np.ascontiguousarray((u*u).T)
    A=carrier(u,w)
    p=np.arange(76)
    new=edges.copy()
    th=angles(u,new)
    S,tests=prices_cpu(th,w,new,validate=True,pre=A)
    initial=float(charge(th,S).sum())
    history=[]
    for cycle in range(20):
        hold=(fold==cycle%5)
        x,y=L@sq[p],R@sq[p]
        base=charge(th,S).T.copy()
        cand=np.sort(rng.choice(len(i),600,replace=False))
        scores=np.zeros((600,2))
        for st in range(0,len(cand),8):
            sel=cand[st:st+8]
            pos=ind[sel]
            cum=np.r_[0,(ind[sel+1]-pos).cumsum()]
            idx=np.arange(cum[-1])+np.repeat(pos-cum[:-1],np.diff(cum))
            v,t=n[idx],k[idx]
            change=sq[p[j[v]]]-sq[p[i[v]]]
            a=np.sqrt(np.maximum(x[t]+dL[v,t,None]*change,0.))
            b=np.sqrt(np.maximum(y[t]+dR[v,t,None]*change,0.))
            # The squared angular distance is invariant under branch signs and orientation.
            delta=charge(np.arctan2(b,a),S.T[t])-base[t]
            per=np.add.reduceat(delta,cum[:-1],axis=0)
            scores[st:st+len(sel),0]=per[:,~hold].sum(1)
            scores[st:st+len(sel),1]=per[:,hold].sum(1)
        ix=np.flatnonzero((scores[:,0]<-1e-14)&(scores[:,1]<=0.))
        rec=dict(round=cycle+1,candidates=len(cand),fold=cycle%5,held=int(hold.sum()),eligible=len(ix),accepted=False)
        if len(ix):
            best=ix[scores[ix,0].argmin()]
            s=cand[best]
            prop=p.copy()
            prop[i[s]],prop[j[s]]=prop[j[s]],prop[i[s]]
            trial=recode(edges,prop)
            tth=angles(u,trial)
            frozen=charge(tth,S)-base.T
            np.testing.assert_allclose(scores[best],[frozen[~hold].sum(),frozen[hold].sum()],atol=2e-13)
            T,_=prices_cpu(tth,w,trial,pre=A)
            ch=charge(tth,T)-base.T
            tr,va=float(ch[~hold].sum()),float(ch[hold].sum())
            rec.update(swap=[int(i[s]),int(j[s])],frozen=scores[best].tolist(),train_delta=tr,validation_delta=va)
            if tr<0 and va<=0:
                rec.update(mixed_at_M16=evidence(u,trial),accepted=True)
                p,new,th,S=prop,trial,tth,T
        rec.update(cost=float(charge(th,S).sum()),peak_host_bytes=peak_rss())
        history.append(rec)
        log(rec)
    return new,dict(leaf_map=p.tolist(),accepted=sum(x['accepted'] for x in history),initial_cost=initial,final_cost=float(charge(th,S).sum()),
                    mixed_at_M16=evidence(u,new),seed=seed,fold_seed=90711,tests=tests,history=history)
def main(name,method):
    start=time.monotonic()
    root=Path('runs')/name
    rep=json.loads((root/'continuous/report.json').read_text())
    path=root/'continuous'/rep['state']
    assert states.digest(path/'state.json')==rep['sha256']
    z=states.read(path)
    u,w=z['u'],z['w']
    if method=='refined':
        probe=root/'probeR/refined'
        e=states.read(probe)['edges']
    else:
        assert method=='protected'
        e=protected_tree()
    out=root/('align'+method)
    out.mkdir()
    def log(rec):
        rec.update(elapsed_s=round(time.monotonic()-start,3))
        print(json.dumps(rec),flush=True)
        with (out/'events.jsonl').open('a') as f: print(json.dumps(rec),file=f)
    new,rec=align(u,w,e,log)
    rec.update(method=method,shape=list(w.shape),parent_sha256=rep['sha256'],old_edges=e.tolist(),new_edges=new.tolist(),
               sha256=states.save(out/'output',edges=new),wall_s=time.monotonic()-start,torch='torch' in sys.modules)
    assert 'torch' not in sys.modules
    (out/'report.json').write_text(json.dumps(rec,indent=2)+'\n')
if __name__=='__main__':main(*sys.argv[1:])
