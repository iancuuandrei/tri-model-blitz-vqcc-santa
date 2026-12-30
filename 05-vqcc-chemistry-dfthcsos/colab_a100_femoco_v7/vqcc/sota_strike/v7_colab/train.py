# SPDX-License-Identifier: Apache-2.0
# Modified 2026 V7-APEX for B=127, R=10, C=43 and 62k signed steps.
"""Serial V5-APEX worker. Each invocation has a fixed input lineage and a fresh process."""
import argparse, gc, ctypes, sys
import apex
from apex import (os, np, t, json, HERE, N, D, GAMMA, BETA, MIB, Raw, Native, Log, Engine,
                  digest, mem, savejson, ref, layout, pooled_tree, tensor, clock, summary)
from cold import score, warm, flush
from quantize import gap_retract, rotate
from cholesky import overparam_psd_init
import scipy.linalg

import states
from shapes_colab import SHAPES, seed_of, base_of, use_skew_tree, use_long_tail
def slot(tag="device0"):
    if sys.platform == "win32":
        kernel=ctypes.WinDLL("kernel32",use_last_error=True)
        kernel.CreateMutexW.restype=ctypes.c_void_p
        kernel.CreateMutexW.argtypes=[ctypes.c_void_p,ctypes.c_int,ctypes.c_wchar_p]
        handle=kernel.CreateMutexW(None,False,f"Local\\FeMoCoV5Apex_{tag}")
        if not handle or ctypes.get_last_error()==183:
            raise RuntimeError("Only one trainer per run tag is allowed")
        return handle
    import fcntl
    lock_dir = HERE / "runs" / tag
    lock_dir.mkdir(parents=True, exist_ok=True)
    fp = open(lock_dir / ".gpu.lock", "w")
    fcntl.flock(fp.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    return fp


def continuous(raw,native,name,log):
    r,b,c=SHAPES[name]
    sd=seed_of(name)
    tie,_,_,_=layout(r)
    u,w=overparam_psd_init(r,b,c,raw.M,seed=sd)
    u=u.reshape(-1,N)
    log("initial",stage=True,e_c_mHa=score(raw,u,w,tie),seed=sd)
    preliminary=np.stack([np.zeros(N-1,dtype=int),np.arange(1,N)],axis=1)
    u,w=warm(raw,native,tie,preliminary,u,w,log)
    flush()
    use_skew=use_skew_tree(name)
    if not use_skew:
        d,v=scipy.linalg.eigh(raw.M,subset_by_index=(D-r*c,D-1),check_finite=False)
        root=np.ascontiguousarray((v[:,::-1]*np.sqrt(d[::-1].clip(0))).T)
        edges=pooled_tree(u,w,tie,root,log)
    path=[(11000,GAMMA),(12500,2.4096e-6),(10500,4.e-7),(11500,4.e-8),(10000,0.)]
    from apex import stiffness,price
    if use_skew:
        from tables import hierarchy
        from geometry import skew_tree,stats
        from flat import Tangent
        edges=skew_tree(u,w,hierarchy(u,w,tie)[1],discount=.15)
        log("tangent_tree",stage=True,**stats(u,w,edges))
        eng=Tangent(raw,tie,edges,c,native,log)
    else:
        eng=Engine(raw,tie,edges,c,native,log)
    if use_long_tail(name): path[-1]=(16500,0.)
    for j,(count,g) in enumerate(path,1):
        if use_skew:
            k=0
            for batch in range(0,count,2500):
                n=min(2500,count-batch)
                u,w=eng.fit(u,w,blocks=1,steps=n,eta=[.00012,.00009,.00005,.00002,0.][j-1],base=g)
                k+=n
        else:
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
        h=stiffness(u,w,tie,edges)
        log("response",phase=j,flat=h.sum(),price=price(4*h).sum(),p99=np.quantile(h,.99))
    states.save(log.path/"gap_corrected",u=u,w=wr,o=orr,tie=tie,edges=edges)
    return dict(status="continuous",e_c_mHa=e,dual=orig,gap_corrected=fixed,
        accepted=eng.accepted,sha256=out,state=f"phase{j}",max_anchor_drift_mHa=eng.drift)
def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("name",choices=SHAPES)
    cli.add_argument("stage",choices=["continuous"])
    args=cli.parse_args()
    handle=slot(args.name)
    name=args.name
    shape=SHAPES[name]
    assert N+shape[0]*shape[1]<=1473
    apex.B=shape[1]
    before=mem()
    shared_gpu = (os.name != "nt") or (os.environ.get("V7_COLAB_SHARED_GPU", "0") == "1")
    if not shared_gpu and before!=0: raise RuntimeError(f"GPU nonempty: {before} MiB")
    if not shared_gpu:
        if int(apex.subprocess.check_output(["nvidia-smi","--query-gpu=memory.free","--format=csv,noheader,nounits","-i","0"]))<4608:
            raise RuntimeError("Less than 4.5 GiB free")
    log=Log(HERE/"runs"/name/args.stage)
    t.backends.cuda.matmul.allow_tf32=False
    t.backends.cudnn.allow_tf32=False
    t.set_num_threads(2)
    t.cuda.init()
    if os.name == "nt" and not shared_gpu:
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
        del raw.raw
        raw.dual()
        log("inputs",stage=True,hashes=raw.hashes,gap=raw.gap,tilt=raw.tilt,
            fci=str(ref.PACKAGED_FCIDUMP),shifts=str(ref.PACKAGED_FIXED_SHIFTS))
        result=continuous(raw,native,name,log)
        log("done",stage=True,**result)
        result.update(wall_s=clock()-log.t0,sampled_peak_MiB=log.peak,
            allocator_peak_MiB=t.cuda.max_memory_reserved()/MIB,shape=shape)
        savejson(log.path/"report.json",result)
    finally:
        flush()
        log("cache_clear",stage=True,reserved_MiB=t.cuda.memory_reserved()/MIB)

if __name__=="__main__":
    main()


