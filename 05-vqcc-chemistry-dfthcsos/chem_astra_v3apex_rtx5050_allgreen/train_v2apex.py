#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 V2-APEX contributors
"""V2-APEX. One native CUDA trainer, cold fits, separate CPU readback.

No factor inputs. Run this file from its own directory. Each shape gets
fresh reference data and a new fit. A run directory is never overwritten.
"""
import argparse
import gc
import sys
sys.dont_write_bytecode = True
from apex import (os, t, np, clock, HERE, SHAPES,
                  N, B, D, BETA, GAMMA, MIB, Raw, Native, Log, Engine,
                  digest, mem, savejson, ref, layout, polar, pooled_tree,
                  tensor, snapshots)
import scipy
from cholesky import overparam_psd_init

LIMIT = {11:12.8, 10:13.8, 9:14.3, 14:14.5}


def score(raw, u, w, tie):
    y = tensor(u,w,tie)
    return float(1000*np.linalg.norm(y.T@y-raw.M))


def flush():
    gc.collect()
    t.cuda.synchronize()
    t.cuda.empty_cache()


def warm(raw,native,tie,edges,u,w,log):
    """Cone curvature includes the Jacobian of the squared weights."""
    c = w.shape[-1]
    eng = Engine(raw,tie,edges,c,native,log,cone=True)
    u,q,steps = eng.solve(u,np.sqrt(w),7600,"positive",gamma=0.,beta=0.,check=True)
    w = q*q
    if steps!=7600 or w.min()<0.:
        raise ArithmeticError("positive warmup incomplete")
    log("cone",stage=True,steps=steps,evals=eng.calls,e_c_mHa=score(raw,u,w,tie),
        min_weight=w.min(),copy_tax=.5*np.sum(abs(w).sum(1)**2-w.sum(1)**2),
        max_anchor_drift_mHa=eng.drift,fp64_trials=eng.direct_trials,anchors=eng.anchors)
    return u,w


def cold(raw,native,name,log):
    r,c = SHAPES[name]
    tie,labels,inc,p = layout(r)
    log("input",stage=True,shape=[r,B,c],system=ref.SYSTEM,hashes=raw.hashes,
        address_labels=labels if r==14 else [int(labels[0]),int(labels[-1])],
        forced=0,duplicates=0,ordered_pairs=p,distinct=len(labels),physical_rows=N+r*B,
        rows=N+len(labels),gap=raw.gap,tilt=raw.tilt,torch=t.__version__,numpy=np.__version__,
        scipy=scipy.__version__,device=t.cuda.get_device_name(),tf32=t.backends.cuda.matmul.allow_tf32,
        pid=os.getpid(),tie_mask=1920 if r==14 else None)
    if name in ("R9B","T14"):
        # PolarQM and the shared support covariances G_k. Orient each
        # column before projecting onto the strictly positive cone.
        u,v,root = polar(raw,r,c,tie,inc,log)
        w = np.maximum(1.e-4,v*np.where(v.sum(1,keepdims=True)<0,-1.,1.))
        y = tensor(u,w,tie)
        w *= np.sqrt(np.vdot(y@raw.M,y)/np.linalg.norm(y@y.T)**2)
        method = "PolarQM + support covariances"
    else:
        u,w = overparam_psd_init(r,B,c,raw.M,seed=42)
        u = u.reshape(-1,N)
        root = None
        method = "pivoted Cholesky + spatial grouping + PSD Procrustes"
    log("initial",stage=True,method=method,e_c_mHa=score(raw,u,w,tie))
    # No tree term during positive warmup. The provisional chart only
    # supplies valid dimensions for the fixed-size solver buffers.
    provisional = np.stack([np.zeros(N-1,dtype=int),np.arange(1,N)],axis=1)
    u,w = warm(raw,native,tie,provisional,u,w,log)
    flush()
    if root is None:
        d,v = scipy.linalg.eigh(raw.M,subset_by_index=(D-r*c,D-1),check_finite=False)
        root = np.ascontiguousarray((v[:,::-1]*np.sqrt(d[::-1].clip(0))).T)
    edges = pooled_tree(u,w,tie,root,log)
    eng = Engine(raw,tie,edges,c,native,log)
    # Anneal only the Givens flatness term. The copy-tax coefficient
    # stays fixed across all signed solves, including hard weight fits.
    path = [(11000,GAMMA),(12500,2.4096e-6),(10500,4.0e-7),(11500,4.0e-8)]
    if r in (9,10):
        path = [(9000,GAMMA),(10500,2.4096e-6),(12000,4.e-7),(14000,4.e-8)]
    if r==14:
        path = [(6800,GAMMA),(7600,2.4096e-6),(7800,2.e-7),(8700,4.e-8)]
    best = None
    for j,(count,gamma) in enumerate(path):
        deadline = log.t0+590 if r==14 else None
        u,w,k = eng.solve(u,w,count,f"signed{j+1}",gamma=gamma,check=j==0,deadline=deadline)
        err = score(raw,u,w,tie)
        log("anneal",stage=True,phase=j+1,gamma=gamma,beta=BETA,steps=k,accepted=eng.accepted,
            evals=eng.calls,e_c_mHa=err,goal=LIMIT[r],max_anchor_drift_mHa=eng.drift,
            fp64_trials=eng.direct_trials,anchors=eng.anchors,backtracks=eng.backtracks)
        if best is None or err<best[0]:
            best = err,u,w,gamma
        if (j>=2 and err<=LIMIT[r]) or (deadline is not None and clock()>=deadline):
            break
    err,u,w,gamma = best
    ec = snapshots(raw,tie,edges,u,w,log,"continuous",steps=eng.accepted,gamma=gamma,
                   max_anchor_drift_mHa=eng.drift)
    log("continuous_gate",e_c_mHa=err,e_out_mHa=ec["e_out_mHa"],allowed=r!=14 or err<=14.5)
    # This file is diagnostic output only. No path for external seeds.
    np.savez(log.path/"continuous.npz",u=u,w=w,tie=tie,edges=edges)
    del eng
    flush()
    if r==14 and err>14.5:
        return dict(shape=[r,B,c],status="continuous_gate",continuous=ec)
    log("lock_source",sha256=digest(HERE/"quantize.py"))
    from quantize import tournament
    result = tournament(raw,native,log,tie,root,u,w,ec)
    result.update(continuous=ec)
    return result


def claim_slot():
    # Reserve one V2 trainer slot only. Unrelated jobs do not own it.
    if os.name=="nt":
        import ctypes as ct
        kernel=ct.WinDLL("kernel32",use_last_error=True)
        kernel.CreateMutexW.restype=ct.c_void_p
        kernel.CreateMutexW.argtypes=[ct.c_void_p,ct.c_int,ct.c_wchar_p]
        handle=kernel.CreateMutexW(None,False,"Local\\FeMoCoV2ApexDevice0")
        if not handle or ct.get_last_error()==183:
            raise RuntimeError("V2 GPU slot unavailable")


def launch(name,suffix):
    claim_slot()
    before=mem()
    t.backends.cuda.matmul.allow_tf32 = False
    t.backends.cudnn.allow_tf32 = False
    t.set_num_threads(2)
    t.cuda.init()
    if "5050" not in t.cuda.get_device_name(0):
        raise RuntimeError("Expected the RTX 5050")
    t.cuda.set_per_process_memory_fraction(3072*MIB/t.cuda.get_device_properties(0).total_memory)
    t.empty(1,device="cuda")
    native = Native()
    if t.cuda.memory_reserved()>1200*MIB:
        raise RuntimeError("Insufficient headroom for CUDA")
    log = Log(HERE/"runs"/(name+suffix))
    log("start",stage=True,preflight_MiB=before,argv=sys.argv[1:],sources={f:digest(HERE/f) for f in
        ("train_v2apex.py","apex.py","cholesky.py")})
    try:
        raw = Raw()
        raw.dual()
        result = cold(raw,native,name,log)
        log("done",stage=True,status=result["status"])
        result.update(wall_s=clock()-log.t0,sampled_peak_MiB=log.peak,
                      allocator_peak_MiB=t.cuda.max_memory_reserved()/MIB)
        savejson(log.path/"report.json",result)
    finally:
        flush()
        log("cache_clear",stage=True,reserved_MiB=t.cuda.memory_reserved()/MIB)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run",choices=list(SHAPES),required=True)
    cli.add_argument("--suffix",default="")
    args = cli.parse_args()
    if not all(c.isalnum() or c in "_-" for c in args.suffix):
        cli.error("Use a simple suffix")
    launch(args.run,args.suffix)
