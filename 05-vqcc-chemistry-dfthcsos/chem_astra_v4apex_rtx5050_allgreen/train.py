# SPDX-License-Identifier: Apache-2.0
"""Serial V4-APEX worker. Each invocation has a fixed input lineage and a fresh process."""
import argparse, gc, ctypes, sys
import apex
from apex import (os, np, t, json, HERE, N, D, GAMMA, BETA, MIB, Raw, Native, Log, Engine,
                  digest, mem, savejson, ref, layout, pooled_tree, tensor, clock, summary)
from train_v2apex import score, warm, flush
from quantize import gap_retract, rotate
from cholesky import overparam_psd_init
import scipy.linalg

import states
V3=HERE.parent/"chem_astra_v3apex_rtx5050_allgreen"
SHAPES=dict(B28=(28,63,24),R10=(10,127,41),B26=(26,63,25))
def slot():
    kernel=ctypes.WinDLL("kernel32",use_last_error=True)
    kernel.CreateMutexW.restype=ctypes.c_void_p
    kernel.CreateMutexW.argtypes=[ctypes.c_void_p,ctypes.c_int,ctypes.c_wchar_p]
    handle=kernel.CreateMutexW(None,False,"Local\\FeMoCoV4ApexDevice0")
    if not handle or ctypes.get_last_error()==183:
        raise RuntimeError("Only one V4 trainer is allowed")
    return handle


def restore(name,raw,tie,log):
    assert name=="R10"
    src=V3/"runs"/name/"continuous"
    files={"continuous.npz":"2c591616bb33a961ada2bb490d4d4348a7d36ab6ad1dddb464235e2f74f35b65",
        "events.jsonl":"7aedc2b41990bc8dd0f57b1637cd84ae4b05259f0ccf7e10759255c07703da11",
        "lineage.json":"a5f1cd065ff2551aebcb7c3d96ac513d4b0bbe65bd45fd97ed6a7a0dbe2d0da3"}
    assert all(digest(src/k)==h for k,h in files.items())
    events=[json.loads(line) for line in (src/"events.jsonl").read_text().splitlines()]
    v2=json.loads((src/"lineage.json").read_text())
    history=v2["stages"]
    assert v2["checkpoint_sha256"]==events[2]["parent_sha256"]=="9fa1f7eff865d9c17254f690a56407345c4d7f13c9ca031f47011bb4c31871e8"
    assert history[1]["hashes"]==events[1]["hashes"]==raw.hashes
    assert history[1]["shape"]==events[0]["shape"]==list(SHAPES[name])
    assert [v["steps"] for v in history if v["tag"]=="cone"]==[7600]
    assert sum(v["steps"] for v in history if v["tag"]=="anneal")==45500
    assert sum(v["steps"] for v in events if v["tag"]=="extend")==40000
    for f in ("train_v3.py","apex.py","quantize.py","cholesky.py","train_v2apex.py"):
        assert digest(V3/f)==events[0]["sources"][f]
    with np.load(src/"continuous.npz",allow_pickle=False) as z:
        assert np.array_equal(tie,z["tie"])
        u,w,edges=z["u"],z["w"],z["edges"]
    e=score(raw,u,w,tie)
    assert abs(e-13.379085734775295)<1.e-8
    savejson(log.path/"lineage.json",dict(root=str(src),checkpoints=files,V2=v2,V3=[
        v for v in events if v["tag"] in ("start","inputs","restore","extend","done")]))
    log("restore",stage=True,e_c_mHa=e,parent_sha256=files["continuous.npz"],training_steps=93100)
    return u,w,edges

def continuous(raw,native,name,log):
    r,b,c=SHAPES[name]
    tie,_,_,_=layout(r)
    if name=="R10":
        u,w,edges=restore(name,raw,tie,log)
        path=[(12000,0.)]*9
    else:
        u,w=overparam_psd_init(r,b,c,raw.M,seed=42)
        u=u.reshape(-1,N)
        log("initial",stage=True,e_c_mHa=score(raw,u,w,tie),seed=42)
        preliminary=np.stack([np.zeros(N-1,dtype=int),np.arange(1,N)],axis=1)
        u,w=warm(raw,native,tie,preliminary,u,w,log)
        flush()
        d,v=scipy.linalg.eigh(raw.M,subset_by_index=(D-r*c,D-1),check_finite=False)
        root=np.ascontiguousarray((v[:,::-1]*np.sqrt(d[::-1].clip(0))).T)
        edges=pooled_tree(u,w,tie,root,log)
        path=[(11000,GAMMA),(12500,2.4096e-6),(10500,4.e-7),(11500,4.e-8),(10000,0.)]+[(12000,0.)]*(8 if name=="B26" else 5)
    eng=Engine(raw,tie,edges,c,native,log)
    for j,(count,g) in enumerate(path,1):
        u,w,k=eng.solve(u,w,count,f"extend{j}",gamma=g,check=j==1)
        e=score(raw,u,w,tie)
        y=tensor(u,w,tie)
        o,_=raw.offsets(y,w)
        orig,_=summary(raw,y,w,o)
        wr,orr=gap_retract(raw,y,w,o)
        wr,orr=rotate(wr,orr)
        yr=tensor(u,wr,tie)
        fixed,_=summary(raw,yr,wr,orr)
        fixed["e_c_mHa"]=1000*np.linalg.norm(yr.T@yr-raw.M)
        log("extend",stage=True,phase=j,gamma=g,beta=BETA,steps=k,accepted=eng.accepted,
            evals=eng.calls,e_c_mHa=e,dual=orig,gap_corrected=fixed,
            max_anchor_drift_mHa=eng.drift,fp64_trials=eng.direct_trials,
            anchors=eng.anchors,backtracks=eng.backtracks)
        out=states.save(log.path/f"phase{j}",u=u,w=w,tie=tie,edges=edges)
        assert k==count
        if j>=5 and e<={"R10":12.62,"B28":11.90,"B26":11.25}[name]:
            break
    states.save(log.path/"gap_corrected",u=u,w=wr,o=orr,tie=tie,edges=edges)
    return dict(status="continuous",e_c_mHa=e,dual=orig,gap_corrected=fixed,
        accepted=eng.accepted,sha256=out,state=f"phase{j}",max_anchor_drift_mHa=eng.drift)
def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("name",choices=SHAPES)
    cli.add_argument("stage",choices=["continuous","lock"])
    args=cli.parse_args()
    handle=slot()
    name=args.name
    shape=SHAPES[name]
    apex.B=shape[1]
    before=mem()
    if int(apex.subprocess.check_output(["nvidia-smi","--query-gpu=memory.free","--format=csv,noheader,nounits","-i","0"]))<4608:
        raise RuntimeError("Less than 4.5 GiB free")
    log=Log(HERE/"runs"/name/args.stage)
    t.backends.cuda.matmul.allow_tf32=False
    t.backends.cudnn.allow_tf32=False
    t.set_num_threads(2)
    t.cuda.init()
    assert "5050" in t.cuda.get_device_name(0)
    t.cuda.set_per_process_memory_fraction(2688*MIB/t.cuda.get_device_properties(0).total_memory)
    t.empty(1,device="cuda")
    try:
        log("start",stage=True,pid=os.getpid(),argv=sys.argv[1:],shape=shape,
            sources={f.name:digest(f) for f in HERE.glob("*.py")},
            preflight_MiB=before,torch=t.__version__,cuda=t.version.cuda,device=t.cuda.get_device_name(),
            numpy=np.__version__,scipy=scipy.__version__,python=sys.version,tf32=t.backends.cuda.matmul.allow_tf32)
        native=Native()
        raw=Raw()
        raw.dual()
        log("inputs",stage=True,hashes=raw.hashes,gap=raw.gap,tilt=raw.tilt,
            fci=str(ref.PACKAGED_FCIDUMP),shifts=str(ref.PACKAGED_FIXED_SHIFTS))
        if args.stage=="continuous":
            result=continuous(raw,native,name,log)
        else:
            from relock import run
            result=run(raw,native,name,log,args.stage)
        log("done",stage=True,**result)
        result.update(wall_s=clock()-log.t0,sampled_peak_MiB=log.peak,
            allocator_peak_MiB=t.cuda.max_memory_reserved()/MIB,shape=shape)
        savejson(log.path/"report.json",result)
    finally:
        flush()
        log("cache_clear",stage=True,reserved_MiB=t.cuda.memory_reserved()/MIB)

if __name__=="__main__":
    main()
