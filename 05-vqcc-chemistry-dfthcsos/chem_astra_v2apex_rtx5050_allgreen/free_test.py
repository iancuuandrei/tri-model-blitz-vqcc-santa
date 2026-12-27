#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 V2-APEX contributors
"""Test whether moving out of the fixed-offset tangent space can close a near miss."""
import sys
import os
import time
import json
from types import SimpleNamespace
sys.dont_write_bytecode=True
os.environ["CUDA_VISIBLE_DEVICES"]=""
from feasible import FixedGap,minimize,BETA,save
from apex import HERE,digest,np,Raw,tensor,layout,decode,N,summary
from quantize import Checks,gap_retract,soften,rotate,polish_one,one_grid,active_offsets,quality


class Log:
    def __init__(self,path):
        self.path=path
        self.t0=time.perf_counter()
        path.mkdir()
    def __call__(self,tag,**values):
        entry=dict(tag=tag,elapsed_s=time.perf_counter()-self.t0,**values)
        line=json.dumps(entry,allow_nan=False)
        with (self.path/"events.jsonl").open("a",encoding="utf-8") as file:
            print(line,file=file)
        print(line,flush=True)


def fit():
    parent=HERE/"runs"/"R11"
    rec=json.loads((parent/"dfthc_math.json").read_text())
    path=parent/rec["archive"]
    assert rec["archive_sha256"]==digest(path)
    log=Log(parent.with_name("R11_free"))
    log("start",cpu_only=True,parent=parent.name,parent_sha256=rec["archive_sha256"],pid=os.getpid(),
        sources={s:digest(HERE/s) for s in ("apex.py","feasible.py","free_test.py","quantize.py","readback.py","tables.py")})
    raw=Raw()
    raw.dual()
    assert raw.hashes==rec["input_sha256"]
    with np.load(path,allow_pickle=False) as archive:
        z=dict(archive)
    edges=z["tree_edges"]
    q=z["angle_words"][N:]
    np.save(log.path/"tree_edges.npy",edges)
    w0=z["W"]
    tie=layout(len(w0))[0]
    u=decode(q,edges)
    f=FixedGap(z,raw.target)
    ker=f.k[np.arange(f.r),np.arange(f.r)]
    d,f.left=np.linalg.eigh(ker)
    b,f.right=np.linalg.eigh(w0.transpose(0,2,1)@ker@w0)
    f.l2=d[:,:,None].clip(0)*b[:,None,:].clip(0)
    f.scale=1./np.sqrt(f.l2+.00010)
    x=np.zeros_like(f.scale).ravel()
    engine=SimpleNamespace(raw=raw,tie=tie,edges=edges)
    pool=[]
    with Checks(log) as checks:
        for i,(rho,steps) in enumerate(((250.,300),(1800.,400),(18000.,450))):
            opt=minimize(f.fg,x,args=(.01980,rho),method="L-BFGS-B",jac=True,
                         options=dict(maxiter=steps,ftol=1.e-14,gtol=1.e-9,maxcor=16,maxls=40))
            x=opt.x
            w,e2sq,_,smooth,_=f.evaluate(x)
            y=tensor(u,w,tie)
            ec=1000*np.linalg.norm(y.T@y-raw.M)
            diff=abs(np.linalg.norm(y.T@y-raw.target)-np.sqrt(e2sq))*1000
            assert diff<1.e-4
            log("free_fit",steps=int(opt.nit),evals=int(opt.nfev),rho=rho,beta=BETA,smooth_tax=smooth,
                e2_mHa=ec,max_anchor_drift_mHa=diff)
            o,_=raw.offsets(y,w,steps=3000)
            o=soften(raw,y,o,.035)
            a,t=gap_retract(raw,y,w,o)
            ya=tensor(u,a,tie)
            _,h=summary(raw,ya,a,t)
            one=one_grid(h,edges)
            one,rows,err=polish_one(h,one,edges)
            t=active_offsets(raw,ya,a,t,rows)
            a,t=gap_retract(raw,ya,a,t)
            a,t=rotate(a,t,iters=180)
            _,h=summary(raw,tensor(u,a,tie),a,t)
            one,_,_=polish_one(h,one,edges,rounds=4)
            out=checks.trial(engine,f"finish_free_{i+1}",q,a,one,t)
            pool.append(out)
            if out["target"]:
                break
        chosen=checks.promote(min(pool,key=quality))
    save(log.path/"report.json",dict(chosen,parent=parent.name,wall_s=time.perf_counter()-log.t0,
                                    cpu_only=True,free_gap=True))
    log("done",metrics=chosen["official"],status=chosen["status"])


if __name__=="__main__":
    fit()
