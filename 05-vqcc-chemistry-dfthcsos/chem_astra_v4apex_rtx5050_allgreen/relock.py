# SPDX-License-Identifier: Apache-2.0
"""V4-APEX full rolling relocks, based on the V2 SHL schedule and Opus's multi-pass method.

Each pass starts with zero frozen angles. Retain the best complete grid by
raw reconstructed e2. All weight updates keep the original smooth copy tax.
"""
from apex import (np,t,json,N,STEP,BETA,layout,dm,digest,splitmass,angles,words,decode,
                  gpu,tensor,savejson)
from quantize import Guided,locked_candidate,pair_polish
from tables import hierarchy,Checks
import states

def measure(raw,tie,th,w,edges):
    u=dm.reconstruct_u_vectors(th/np.pi,edges)
    y=tensor(u,w,tie)
    return float(1000*np.linalg.norm(y.T@y-raw.M))

def angular_costs(th,w,edges,sub):
    # ||a_i||^2 = (W_i @ Y) @ (W_i @ Y).T,
    # Y Y.T = W.T @ ((U @ U.T)**2) @ W for each private group.
    u=dm.reconstruct_u_vectors(th/np.pi,edges)
    v=u.reshape(*w.shape[:2],N)
    k=(v@v.transpose(0,2,1))**2
    gram=w.transpose(0,2,1)@k@w
    mass=np.einsum("ijk,ijk->ij",w@gram,w).reshape(-1,1)
    return np.maximum(mass,0)*(u*u@sub.T)

def batches(size,turn):
    if turn==1:
        fractions=np.r_[np.geomspace(.001,.12,246),np.geomspace(.12,1.,75)[1:]]
    elif turn==2:
        fractions=np.r_[np.geomspace(.001,.012,70),np.geomspace(.012,.14,176)[1:],
                        np.geomspace(.14,1.,76)[1:]]
    else:
        fractions=np.r_[np.geomspace(.0008,.008,65),np.geomspace(.008,.15,181)[1:],
                        np.geomspace(.15,1.,76)[1:]]
    counts=np.rint(fractions*size).astype(int)
    assert len(set(counts))==len(counts)==320 and counts[-1]==size and np.all(np.diff(counts)>0)
    return counts

def relock(eng,start,turn):
    tie,edges,log=eng.tie,eng.edges,eng.log
    sub=splitmass(edges)
    tag="SHL320" if turn==1 else f"relock{turn}"
    th,w=start
    th=th.copy()
    mask=np.zeros_like(th,dtype=bool)
    eng.guide.zero_()
    eng.setmode(True)
    eng.free.fill_(True)
    accepted0=eng.accepted
    if turn>1:
        parent=words(th)
        before=measure(eng.raw,tie,th,w,edges)
        h=angular_costs(th,w,edges,sub)
        # No fixed entries. A smooth, periodic term in the opening solve
        # lets high-curvature branches stay close to *any* word. This
        # avoids keeping an arbitrary hard prefix between passes.
        cutoff=np.partition(h.ravel(),-2231)[-2231]
        opening=[(360,.045),(640,.012)] if turn==2 else [(500,.018),(800,.0035)]
        for k,rate in opening:
            ratio=h/(h+max(1.e-30,cutoff))
            eng.guide.copy_(gpu(rate*h*ratio**2))
            th,w,n=eng.solve(th,w,k,tag+"-open",locked=mask)
            err=measure(eng.raw,tie,th,w,edges)
            log("free_relaxation",turn=turn,initial_mHa=before,free=mask.size,locked=0,
                e_c_mHa=err,steps=n,beta=BETA,periodic=rate,changes=int(np.sum(words(th)!=parent)),
                moved_off_grid=int(np.sum(abs(th/STEP-np.rint(th/STEP))>1.e-9)))
            h=angular_costs(th,w,edges,sub)
        eng.guide.zero_()
    counts=batches(mask.size,turn)
    confidence=(.64,.72,.44)[turn-1]
    previous=0
    for j,count in enumerate(counts,1):
        h=angular_costs(th,w,edges,sub)
        near=np.rint(th/STEP)
        delta=np.minimum(.5,abs(th/STEP-near))
        priority=h*(1.03-2.*delta)**confidence
        priority[mask]=-1.
        needed=int(count)-previous
        ix=np.argpartition(-priority.ravel(),needed-1)[:needed]
        threshold=priority.ravel()[ix].min()
        mask.ravel()[ix]=True
        previous=int(count)
        th[mask]=near[mask]*STEP
        if turn==1:
            eng.set_guide(h,mask,threshold)
            budget=125 if eng.r==11 else 141
            if j<=12:
                budget+=40
            elif j>246:
                budget=80
        else:
            ratio=h/(h+max(threshold,1.e-20))
            f=count/mask.size
            if turn==2:
                rate=np.clip(.007*(f/.02)**.64,.001,.085)*ratio**2
                budget=90 if j<=70 else (146 if j<=245 else 88)
            else:
                rate=np.clip(.012*(f/.02)**.78,.0015,.16)*ratio**1.65
                budget=112 if j<=65 else (160 if j<=245 else 106)
            eng.guide.copy_(gpu(rate*h*(~mask)))
        if j==len(counts):
            budget=650
        th,w,it=eng.solve(th,w,budget,tag,locked=mask,check=(turn==1 and j==1))
        if j==1 or j%10==0:
            merit,err=eng.full(eng.x)
            log("wave",phase=tag,wave=j,locked=previous,free=mask.size-previous,
                steps=eng.accepted-accepted0,merit=merit,fit_mHa=err)
        if j%80==0 or j==120:
            state=states.save(log.path/f"turn{turn}_{j}",w=w,theta=th,locked=mask,edges=edges)
            log("checkpoint",turn=turn,wave=j,sha256=state)
    assert mask.all() and np.max(np.abs(th/STEP-np.rint(th/STEP)))<1.e-9
    return locked_candidate(eng,th,w,tag,turn=turn,rounds=len(counts),accepted=eng.accepted-accepted0,
                    initial_locked=0,confidence=confidence,changed=int(np.sum(words(th)!=parent)) if turn>1 else None)

def run(raw,native,name,log,stage):
    assert stage=="lock"
    prev=log.path.parent/"continuous"
    report=json.loads((prev/"report.json").read_text())
    path=prev/report["state"]/"state.json"
    assert digest(path)==report["sha256"]
    z=states.read(path.parent)
    u,w,tie=z["u"],z["w"],z["tie"]
    r,b,c=w.shape
    assert np.array_equal(tie,layout(r)[0]) and report["shape"]==list(w.shape)
    edges=hierarchy(u,w,tie)[1]
    np.save(log.path/"tree_edges.npy",edges)
    th=angles(u,edges)
    err=measure(raw,tie,th,w,edges)
    assert abs(err-report["e_c_mHa"])<1.e-7
    log("cluster",stage=True,parent_sha256=digest(path),shape=list(w.shape),tree="cluster",
        e_c_mHa=err,depth=int(splitmass(edges).sum(0).max()))
    with Checks(log) as checks:
        eng=Guided(raw,tie,edges,c,native,log)
        eng.checks=checks
        eng.replay_radius2=.0009
        # Short readjustment of the depth penalty on the chosen cluster tree.
        u,w,k=eng.solve(u,w,2000,"tree_polish",gamma=4.e-7)
        th=angles(u,edges)
        log("tree_polish",stage=True,steps=k,gamma=4.e-7,e_c_mHa=measure(raw,tie,th,w,edges))
        scores={}
        ranking=lambda item: item[2]["e2_mHa"]
        best=None
        for turn in (1,2,3):
            if turn>1:
                th,w=best[0].astype(float)*STEP,best[1]
            current=relock(eng,(th,w),turn)
            tag="SHL320" if turn==1 else f"relock{turn}"
            scores[tag]=ranking(current)
            best=min((current,best),key=ranking) if best is not None else current
            log("retain",stage=True,turn=turn,e2_mHa=ranking(current),best_e2_mHa=ranking(best))
        pairs=pair_polish(eng,best)
        scores["pairs"]=ranking(pairs)
        bestkey=min(scores,key=scores.get)
        best=min((best,pairs),key=ranking)
        archive=log.path/"candidates"/bestkey/"candidate.npz"
        metrics=json.loads((archive.parent/"dfthc_math.json").read_text())
        assert digest(archive)==metrics["archive_sha256"]
        result=dict(status="locked",best=bestkey,tree="cluster",passes=scores,
            parent_sha256=digest(path),candidate_sha256=digest(archive),accepted=eng.accepted,
            evals=eng.calls,max_anchor_drift_mHa=eng.drift,fp64_trials=eng.direct_trials,
            e2_mHa=ranking(best),provisional_one_body=True)
        del eng
    return result
