# SPDX-License-Identifier: Apache-2.0
"""Serial V3-APEX worker. Each invocation has a fixed input lineage and a fresh process."""
import argparse, gc, ctypes, sys
import apex
from apex import (os, np, t, json, HERE, N, D, GAMMA, BETA, MIB, Raw, Native, Log, Engine,
                  digest, mem, savejson, ref, layout, pooled_tree, tensor, clock, summary)
from train_v2apex import score, warm, flush
from quantize import gap_retract, rotate
from cholesky import overparam_psd_init
import scipy.linalg

V2=HERE.parent/"chem_astra_v2apex_rtx5050_allgreen"
PARENTS={
    "R11":("7b5ee3893f88ab042d8cbe75adf077ba140e71170e5cefd7cb60a482918f1dd5",
           "9e6804c696839fcf23fefb49e8e6345282ba94932f79c15afa2a9ed8b742c5ac"),
    "R10":("9fa1f7eff865d9c17254f690a56407345c4d7f13c9ca031f47011bb4c31871e8",
           "59fec13ecb9d0139a0309a58a3ebe0874df6eaf2f1d58a63a1cc893633cabac7")
}
SHAPES=dict(R11=(11,127,37),B24=(24,63,27),B22=(22,63,33),R10=(10,127,41))
def slot():
    kernel=ctypes.WinDLL("kernel32",use_last_error=True)
    kernel.CreateMutexW.restype=ctypes.c_void_p
    kernel.CreateMutexW.argtypes=[ctypes.c_void_p,ctypes.c_int,ctypes.c_wchar_p]
    handle=kernel.CreateMutexW(None,False,"Local\\FeMoCoV3ApexDevice0")
    if not handle or ctypes.get_last_error()==183:
        raise RuntimeError("Only one V3 trainer is allowed")
    return handle

def restore(name,raw,tie,log):
    base=V2/"runs"/name
    cfile,events=base/"continuous.npz",base/"events.jsonl"
    if (digest(cfile),digest(events))!=PARENTS[name]:
        raise ValueError("wrong V2 lineage")
    history=[json.loads(line) for line in events.read_text().splitlines()]
    history=history[:1+next(i for i,v in enumerate(history) if v["tag"]=="continuous")]
    src=V2/"provenance"/name if name=="R11" else V2
    assert all(digest(src/f)==h for f,h in history[0]["sources"].items())
    assert history[1]["hashes"]==raw.hashes
    assert history[1]["shape"]==list(SHAPES[name])
    assert [v["steps"] for v in history if v["tag"]=="cone"]==[7600]
    assert sum(v["steps"] for v in history if v["tag"]=="anneal")==45500
    with np.load(cfile,allow_pickle=False) as z:
        assert np.array_equal(tie,z["tie"])
        u,w,edges=z["u"],z["w"],z["edges"]
    e=score(raw,u,w,tie)
    assert abs(e-history[-1]["e_c_mHa"])<1.e-8
    savejson(log.path/"lineage.json",dict(root=str(V2),checkpoint=str(cfile),
        checkpoint_sha256=digest(cfile),events_sha256=digest(events),source_root=str(src),
        stages=[v for v in history if v["tag"] in ("start","input","initial","cone","anneal","continuous")]))
    log("restore",stage=True,e_c_mHa=e,parent_sha256=digest(cfile),training_steps=53100)
    return u,w,edges

def continuous(raw,native,name,log):
    r,b,c=SHAPES[name]
    tie,_,_,_=layout(r)
    if name in PARENTS:
        u,w,edges=restore(name,raw,tie,log)
        path=[(10000,g) for g in (4.e-8,1.e-8,2.e-9,0.)]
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
        path=[(11000,GAMMA),(12500,2.4096e-6),(10500,4.e-7),(11500,4.e-8),(10000,0.)]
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
        np.savez(log.path/f"phase{j}.npz",u=u,w=w,tie=tie,edges=edges)
        assert k==count
    out=log.path/"continuous.npz"
    np.savez(out,u=u,w=w,tie=tie,edges=edges)
    np.savez(log.path/"gap_corrected.npz",u=u,w=wr,o=orr,tie=tie,edges=edges)
    return dict(status="continuous",e_c_mHa=e,dual=orig,gap_corrected=fixed,
        accepted=eng.accepted,sha256=digest(out),max_anchor_drift_mHa=eng.drift)

def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("name",choices=SHAPES)
    cli.add_argument("stage",choices=["continuous","lock","rescue"])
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
