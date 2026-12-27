# SPDX-License-Identifier: Apache-2.0
"""Additional soft-grid continuation on the very same V3 data and cluster tree.

Every angle is movable while the price of leaving the grid rises. The
stiffness estimates are refreshed between solves but fixed inside a line
search. Stage "basin" instead begins in the already quantized basin.
"""
import sys, os, gc, argparse
import apex
from apex import (np,t,json,N,STEP,BETA,HERE,Raw,Native,Log,clock,digest,layout,savejson,
                  splitmass,angles,words,decode,gpu,mem,MIB,tensor)
from quantize import Guided,locked_candidate,pair_polish
from tables import Checks
from train_v3 import slot,flush,SHAPES
from relock import angular_costs,measure

def set_penalty(eng,h,mask,tau):
    rate=tau/(1.+(4*h/2.6e-8)**.385)
    # The loss term is scale*sin^2(64 theta)/4096. Its quadratic
    # coefficient around an integer word is exactly scale.
    scale=h*np.minimum(rate,.9)*(~mask)
    eng.guide.copy_(gpu(scale))

def release(eng,th,w,mode):
    log=eng.log
    sub=splitmass(eng.edges)
    mask=np.zeros_like(th,dtype=bool)
    approach=[(.04,900),(.08,900),(.14,1050),(.22,1200),(.32,1500),
              (.46,1500),(.62,1500),(.84,1800),(1.08,1800),(1.36,1800),
              (1.72,1800),(2.12,1600),(2.6,1400),(3.25,1200),(4.,1000)]
    if mode=="basin":
        approach=[(4.,900),(2.2,1150),(1.3,1350),(.85,1500),(.59,2200),(.46,2400)]+approach[6:]
    for k,(tau,n) in enumerate(approach):
        for j in range(2):
            h=angular_costs(th,w,eng.edges,sub)
            set_penalty(eng,h,mask,tau)
            prev=words(th)
            th,w,it=eng.solve(th,w,n//2,"periodic",locked=mask,check=(k==j==0))
            dist=np.abs(th/STEP-np.rint(th/STEP))
            merit,err=eng.full(eng.x)
            log("ramp",tau=tau,steps=it,accepted=eng.accepted,changes=int((words(th)!=prev).sum()),
                fit_mHa=err,merit=merit,stiff_off_word=float(dist[h>=.004].mean()),
                mean_off_word=float(dist.mean()),unlocked=mask.size)
        if k%4==3 or k==len(approach)-1:
            np.savez(log.path/f"ramp{k}.npz",w=w,theta=th,edges=eng.edges)
    return th,w

def harden(eng,th,w):
    sub=splitmass(eng.edges)
    mask=np.zeros_like(th,dtype=bool)
    schedule=np.r_[np.geomspace(.001,.12,137),np.geomspace(.12,1.,64)[1:]]
    counts=np.rint(schedule*mask.size).astype(int)
    prev=0
    for j,count in enumerate(counts,1):
        h=angular_costs(th,w,eng.edges,sub)
        nearest=np.rint(th/STEP)
        dist=np.abs(th/STEP-nearest)
        priority=h*(1.015-2.*np.minimum(.5,dist))**2
        priority[mask]=-1.
        ids=np.argpartition(-priority.ravel(),count-prev-1)[:count-prev]
        mask.ravel()[ids]=True
        prev=int(count)
        th[mask]=nearest[mask]*STEP
        tau=4.+8.*min(1.,(count/mask.size)/.16)**.75
        set_penalty(eng,h,mask,tau)
        steps=90 if j<=137 else 72
        th,w,it=eng.solve(th,w,steps if j<len(counts) else 900,"anneal-lock",locked=mask)
        if j==1 or j%10==0:
            merit,e=eng.full(eng.x)
            eng.log("wave",phase="anneal-lock",tau=tau,wave=j,steps=eng.accepted,locked=prev,
                    free=mask.size-prev,fit_mHa=e,merit=merit)
    assert mask.all() and np.max(np.abs(th/STEP-np.rint(th/STEP)))<1.e-9
    return locked_candidate(eng,th,w,"relock_anneal",rounds=len(counts),accepted=eng.accepted)

def fit(name,mode,raw,native,log):
    base=log.path.parent
    info=json.loads((base/"continuous"/"report.json").read_text())
    parent=json.loads((base/"lock"/"report.json").read_text())
    grid=base/"lock"/"candidates"/parent["best"]/"candidate.npz"
    assert digest(grid)==parent["candidate_sha256"]
    path=base/"continuous"/"continuous.npz"
    assert digest(path)==info["sha256"]==parent["parent_sha256"]
    with np.load(path,allow_pickle=False) as z:
        u,w,tie=z["u"],z["w"],z["tie"]
    assert np.array_equal(tie,layout(len(w))[0])
    with np.load(grid,allow_pickle=False) as z:
        edges=z["tree_edges"]
        if mode=="basin":
            th=z["angle_words"][N:].astype(float)*STEP
            w=z["W"]
            path=grid
            err=parent["e2_mHa"]
        else:
            th=angles(u,edges)
            err=info["e_c_mHa"]
    got=measure(raw,tie,th,w,edges)
    assert abs(got-err)<1.e-8
    log("source",stage=True,sha256=digest(path),tree="cluster",input_mHa=got,source=str(path.relative_to(HERE)))
    np.save(log.path/"tree_edges.npy",edges)
    with Checks(log) as checks:
        eng=Guided(raw,tie,edges,w.shape[-1],native,log)
        eng.checks=checks
        eng.replay_radius2=.0009
        th,w=release(eng,th,w,mode)
        grid=harden(eng,th,w)
        scores={"relock_anneal":grid[2]["e2_mHa"]}
        if scores["relock_anneal"]<20.25:
            pairs=pair_polish(eng,grid)
            scores["pairs"]=pairs[2]["e2_mHa"]
        key=min(scores,key=scores.get)
        cfile=log.path/"candidates"/key/"candidate.npz"
        result=dict(status="locked",best=key,tree="cluster",passes=scores,mode=mode,
            parent_sha256=digest(path),candidate_sha256=digest(cfile),accepted=eng.accepted,
            evals=eng.calls,max_anchor_drift_mHa=eng.drift,fp64_trials=eng.direct_trials,
            e2_mHa=scores[key],provisional_one_body=True)
        del eng
    return result

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("name",choices=SHAPES)
    parser.add_argument("mode",choices=("rescue","basin"))
    args=parser.parse_args()
    handle=slot()
    shape=SHAPES[args.name]
    apex.B=shape[1]
    assert int(apex.subprocess.check_output(["nvidia-smi","--query-gpu=memory.free","--format=csv,noheader,nounits","-i","0"]))>=4608
    before=mem()
    log=Log(HERE/"runs"/args.name/args.mode)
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
        result=fit(args.name,args.mode,raw,native,log)
        log("done",stage=True,**result)
        result.update(wall_s=clock()-log.t0,sampled_peak_MiB=log.peak,
            allocator_peak_MiB=t.cuda.max_memory_reserved()/MIB,shape=shape)
        savejson(log.path/"report.json",result)
    finally:
        flush()
        log("cache_clear",stage=True,reserved_MiB=t.cuda.memory_reserved()/MIB)
if __name__=="__main__":
    main()
