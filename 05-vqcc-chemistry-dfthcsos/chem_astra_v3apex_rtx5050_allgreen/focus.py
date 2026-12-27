# SPDX-License-Identifier: Apache-2.0
"""Extra targeted relock after three complete 320-wave runs, in the same V3 lineage."""
import os,sys,json
import apex
from apex import (np,t,HERE,Raw,Native,Log,digest,layout,savejson,splitmass,STEP,clock,mem,MIB,gpu)
from quantize import Guided,locked_candidate,pair_polish
from tables import Checks
from train_v3 import slot,flush,SHAPES
from relock import angular_costs,measure

def focus(name,raw,native,log,mode):
    previous=log.path.parent/"lock"
    prior=json.loads((previous/"report.json").read_text())
    assert prior["status"]=="locked"
    tie=layout(prior["shape"][0])[0]
    if mode=="focus":
        path=previous/"turn2_160.npz"
        with np.load(path,allow_pickle=False) as z:
            th,w,locked,edges=z["theta"],z["w"],z["locked"],z["edges"]
        assert np.array_equal(edges,np.load(previous/"tree_edges.npy"))
        with np.load(previous/"turn2_320.npz",allow_pickle=False) as z:
            assert np.array_equal(z["theta"][locked],th[locked])
        # Exact measured point from pass 2. Begin with the existing locks.
        assert (name!="R11" or digest(path)=="ecc5ce1f8198dc4f192db2ebd556697460afcfd2b95b466e7829dec27357b206")
    else:
        path=previous/"candidates"/prior["best"]/"candidate.npz"
        assert digest(path)==prior["candidate_sha256"]
        with np.load(path,allow_pickle=False) as z:
            th,w,edges=z["angle_words"][76:].astype(float)*STEP,z["W"],z["tree_edges"]
        h=angular_costs(th,w,edges,splitmass(edges))
        locked=np.zeros_like(th,dtype=bool)
        locked.ravel()[np.argpartition(-h.ravel(),2230)[:2231]]=True
    sub=splitmass(edges)
    n0=int(locked.sum())
    original=th[locked].copy()
    log("source",stage=True,path=str(path.relative_to(HERE)),sha256=digest(path),
        e_start_mHa=measure(raw,tie,th,w,edges),locked=n0,free=locked.size-n0)
    np.save(log.path/"tree_edges.npy",edges)
    with Checks(log) as checks:
        eng=Guided(raw,tie,edges,w.shape[-1],native,log)
        eng.checks=checks
        eng.replay_radius2=.0009
        # First allow motion of every unconstrained entry with a weak
        # periodic cost only for the next band of stiff angles.
        for n in (1500,1700):
            h=angular_costs(th,w,edges,sub)
            ratio=h/(h+max(1.e-18,np.percentile(h[~locked],99.8)))
            eng.guide.copy_(gpu(.003*h*ratio**2*(~locked)))
            th,w,k=eng.solve(th,w,n,"settle",locked=locked)
            log("settle",steps=k,locked=n0,free=locked.size-n0,e_mHa=measure(raw,tie,th,w,edges))
        counts=np.r_[np.geomspace(n0,.14*locked.size,165)[1:],np.geomspace(.14,.46,61)[1:]*locked.size,
                     np.geomspace(.46,1.,37)[1:]*locked.size]
        counts=np.rint(counts).astype(int)
        assert len(set(counts))==260 and counts[-1]==locked.size
        prev=n0
        for j,count in enumerate(counts,1):
            h=angular_costs(th,w,edges,sub)
            nearest=np.rint(th/STEP)
            delta=np.minimum(.5,abs(th/STEP-nearest))
            priority=h*(1.025-2.*delta)**(.54 if mode=="focus" else .42)
            priority[locked]=-1.
            ids=np.argpartition(-priority.ravel(),count-prev-1)[:count-prev]
            locked.ravel()[ids]=True
            prev=int(count)
            th[locked]=nearest[locked]*STEP
            tau=priority.ravel()[ids].min()
            ratio=h/(h+max(tau,1.e-20))
            f=count/locked.size
            rate=np.clip((.012 if mode=="focus" else .015)*(f/.02)**.82,.002,.2)*ratio**1.5
            eng.guide.copy_(gpu(rate*h*(~locked)))
            steps=226 if j<=164 else (130 if j<=224 else 86)
            if j==len(counts): steps=1000
            th,w,k=eng.solve(th,w,steps,"focus",locked=locked)
            if j==1 or j%10==0:
                merit,e=eng.full(eng.x)
                log("wave",phase=mode,wave=j,steps=eng.accepted,locked=prev,free=locked.size-prev,
                    fit_mHa=e,merit=merit)
            if j%65==0:
                np.savez(log.path/f"step{j}.npz",w=w,theta=th,locked=locked,edges=edges)
        assert locked.all() and np.max(np.abs(th/STEP-np.rint(th/STEP)))<1.e-9
        item=locked_candidate(eng,th,w,"relock_focus",rounds=len(counts),accepted=eng.accepted)
        scores={"relock_focus":item[2]["e2_mHa"]}
        if scores["relock_focus"]<20.25:
            pairs=pair_polish(eng,item)
            scores["pairs"]=pairs[2]["e2_mHa"]
        key=min(scores,key=scores.get)
        cfile=log.path/"candidates"/key/"candidate.npz"
        result=dict(status="locked",best=key,tree="cluster",passes=scores,mode=mode,
            parent_sha256=digest(path),candidate_sha256=digest(cfile),accepted=eng.accepted,
            evals=eng.calls,max_anchor_drift_mHa=eng.drift,fp64_trials=eng.direct_trials,
            e2_mHa=scores[key],provisional_one_body=True)
        del eng
    return result

def main(name,mode):
    assert name in SHAPES and mode in ("focus","prefix")
    handle=slot()
    shape=SHAPES[name]
    apex.B=shape[1]
    assert int(apex.subprocess.check_output(["nvidia-smi","--query-gpu=memory.free","--format=csv,noheader,nounits","-i","0"]))>=4608
    before=mem()
    log=Log(HERE/"runs"/name/mode)
    t.backends.cuda.matmul.allow_tf32=False
    t.backends.cudnn.allow_tf32=False
    t.set_num_threads(2)
    t.cuda.init()
    assert "5050" in t.cuda.get_device_name(0)
    t.cuda.set_per_process_memory_fraction(2688*MIB/t.cuda.get_device_properties(0).total_memory)
    t.empty(1,device="cuda")
    try:
        log("start",stage=True,argv=sys.argv[1:],pid=os.getpid(),shape=shape,preflight_MiB=before,
            sources={f.name:digest(f) for f in HERE.glob("*.py")})
        native=Native()
        raw=Raw()
        raw.dual()
        log("inputs",stage=True,hashes=raw.hashes,gap=raw.gap,tilt=raw.tilt)
        result=focus(name,raw,native,log,mode)
        log("done",stage=True,**result)
        result.update(wall_s=clock()-log.t0,sampled_peak_MiB=log.peak,
            allocator_peak_MiB=t.cuda.max_memory_reserved()/MIB,shape=shape)
        savejson(log.path/"report.json",result)
    finally:
        flush()
        log("cache_clear",stage=True,reserved_MiB=t.cuda.memory_reserved()/MIB)
if __name__=="__main__":
    main(*sys.argv[1:])
