# SPDX-License-Identifier: Apache-2.0
"""Rank-truncated private PSD block projections followed by fully free U,W recovery."""
from apex import np, HERE, tensor, proj, digest, layout, summary, json, D
from scipy.linalg import solve_triangular, orthogonal_procrustes, qr
from cold import score
from flat import Tangent
from quantize import gap_retract,rotate
import states

def reduce_vectors(raw,u,w,c,log,sweeps=12):
    r,b,_=w.shape
    p=proj(u).reshape(r,b,D)
    L=np.linalg.cholesky(p@p.transpose(0,2,1))
    q=np.concatenate([solve_triangular(l,v,lower=True,check_finite=False) for l,v in zip(L,p)])
    cross=(q@q.T).reshape(r,b,r,b).transpose(0,2,1,3)
    target=np.array([(z@raw.M)@z.T for z in q.reshape(r,b,D)])
    def psd(h):
        d,v=np.linalg.eigh(h)
        return v[:,-c:]*np.sqrt(d[-c:].clip(0))
    z=L.transpose(0,2,1)@w
    t=np.array([psd(f@f.T) for f in z])
    keep=[qr(f,mode='economic',pivoting=True,check_finite=False)[2][:c] for f in z]
    projected=np.empty((r,r,b,c))
    for j in range(r): projected[:,j]=cross[:,j]@t[j]
    for k in range(sweeps+1):
        if k in (0,1,4,sweeps):
            # Undo the arbitrary eigenvector rotation before reintroducing the copy tax.
            out=[]
            for l,x,old,ids in zip(L,t,z,keep):
                rot,_=orthogonal_procrustes(x,old[:,ids])
                out.append(solve_triangular(l.T,x@rot,lower=False))
            wj=np.stack(out)
            log('rank_drop',sweep=k,c=c,e_raw_mHa=score(raw,u,wj,layout(r)[0]))
        if k<sweeps:
            for i in range(r):
                y=projected[i].transpose(1,0,2).reshape(b,r*c)
                t[i]=psd(target[i]+t[i]@t[i].T-y@y.T)
                projected[:,i]=cross[:,i]@t[i]
    return wj

def recover(raw,native,name,log):
    parent,r,c={'K':('C',9,45),'J':('D',11,36)}[name]
    root=HERE/'runs'/parent/'continuous'
    report=json.loads((root/'report.json').read_text())
    folder=root/report['state']
    assert digest(folder/'state.json')==report['sha256']
    events=list(map(json.loads,(root/'events.jsonl').read_text().splitlines()))
    assert next(e for e in events if e['tag']=='inputs')['hashes']==raw.hashes
    assert next(e for e in events if e['tag']=='initial')['seed']==42
    z=states.read(folder)
    u,w,tie,edges=(z[k] for k in ('u','w','tie','edges'))
    assert w.shape==(r,127,48 if name=='K' else 37)
    assert np.array_equal(tie,layout(r)[0])
    log('initial',stage=True,seed=42,source=parent,parent_sha256=report['sha256'],from_c=w.shape[2],to_c=c)
    w=reduce_vectors(raw,u,w,c,log)
    eng=Tangent(raw,tie,edges,c,native,log)
    for j,(eta,base,steps) in enumerate(((5e-5,4e-7,2500),(2e-5,4e-8,2500),(8e-6,1.e-8,2500),(0.,0.,2500)),1):
        u,w=eng.fit(u,w,blocks=1,steps=steps,eta=eta,base=base)
        sha=states.save(log.path/f'phase{j}',u=u,w=w,tie=tie,edges=edges)
        log('free_recovery',phase=j,steps=steps,e_raw_mHa=score(raw,u,w,tie),sha256=sha,stage=True)
    y=tensor(u,w,tie)
    o,_=raw.offsets(y,w)
    wr,orr=gap_retract(raw,y,w,o)
    wr,orr=rotate(wr,orr)
    fixed,_=summary(raw,tensor(u,wr,tie),wr,orr)
    fixed['e_c_mHa']=score(raw,u,wr,tie)
    states.save(log.path/'gap_corrected',u=u,w=wr,o=orr,tie=tie,edges=edges)
    return dict(status='continuous',e_c_mHa=score(raw,u,w,tie),gap_corrected=fixed,accepted=eng.accepted,sha256=sha,state=f'phase{j}',max_anchor_drift_mHa=eng.drift)

