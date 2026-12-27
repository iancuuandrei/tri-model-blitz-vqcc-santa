#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 V2-APEX contributors
"""Constrained FP64 endgame on verified local V2 words, CPU only.

Perturb W only in the null space of the fitted offset. This preserves the
absorbed one-body matrix and the SOS gap. Keep the V1 smooth penalty in the
objective and enforce an explicit two-body feasibility inequality using a
quadratic exterior penalty. The additional constraint changes the relative
price of two-body error while the inequality is violated.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
sys.dont_write_bytecode=True
from readback import HERE,load,PINS,digest,dm,np,N
from scipy.optimize import minimize

BETA=1.e-5
I,J=np.tril_indices(N)
SC=np.sqrt(1.+(I!=J))


def save(path,data):
    path.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n",encoding="utf-8")


def official_m():
    raw,fixed=load()
    mat=raw["tei"][I,J][:,I,J]*SC[:,None]*SC
    s=dm.symmetric_from_lower(fixed["Hsym_lower"],N).astype(float)
    sym=np.outer(s[I,J]*SC,(I==J).astype(float))
    mat+=.5*(sym+sym.T)
    return mat


def tax(w):
    a=np.hypot(w,1.e-4)
    ell=a.sum(1)
    signed=w.sum(1)
    return .5*np.sum(ell**2-signed**2),ell[:,None,:]*(w/a)-signed[:,None,:]


class FixedGap:
    """Exact Gram contraction with the residual anchored in FP64."""
    def __init__(self,z,mat):
        self.w0=w=z["W"]
        self.o=z["H2_I"]-w.sum(1)
        self.r,self.b,c=w.shape
        self.u=z["U"].reshape(-1,N)
        p=self.u[:,I]*self.u[:,J]*SC
        y=(w.transpose(0,2,1)@p.reshape(self.r,self.b,-1)).reshape(-1,len(I))
        e=y.T@y-mat
        self.e02=np.vdot(e,e)
        self.k=(p@p.T).reshape(self.r,self.b,self.r,self.b).transpose(0,2,1,3).copy()
        p=p.reshape(self.r,self.b,-1)
        self.lin=(p@e)@p.transpose(0,2,1)
        self.g0=w@w.transpose(0,2,1)
        # Orthogonal right complement of the physical offsets.
        null=np.linalg.qr(self.o[:,:,None],mode="complete")[0][:,:,1:]
        ker=self.k[np.arange(self.r),np.arange(self.r)]
        wq=w@null
        a,self.left=np.linalg.eigh(ker)
        b,right=np.linalg.eigh(wq.transpose(0,2,1)@ker@wq)
        self.right=null@right
        self.l2=a[:,:,None].clip(0)*b[:,None,:].clip(0)
        self.scale=1./np.sqrt(self.l2+.00045)
        self.x0=np.zeros_like(self.l2).ravel()
        self.calls=0

    def transform(self,z):
        return self.w0+self.left@(z.reshape(self.scale.shape)*self.scale)@self.right.transpose(0,2,1)

    def evaluate(self,z):
        w=self.transform(z)
        delta=w@w.transpose(0,2,1)-self.g0
        cov=(self.k@delta[None]@self.k.transpose(0,1,3,2)).sum(1)
        e2sq=self.e02+np.sum((2*self.lin+cov)*delta)
        err_grad=(self.lin+cov)@w
        value,grad=tax(w)
        return w,e2sq,err_grad,value,grad

    def fg(self,z,target,rho):
        self.calls+=1
        w,e2sq,err_grad,v,g=self.evaluate(z)
        excess=max(0.,e2sq-target*target)
        f=.25*e2sq+BETA*v+(.125*rho/target**2)*excess**2
        gw=(1.+rho*excess/target**2)*err_grad+BETA*g
        gz=self.left.transpose(0,2,1)@gw@self.right
        return float(f*1.e6),(gz*self.scale).ravel()*1.e6


def rank(rec):
    a=rec["official"]
    return (not rec["shape_target"],not rec["target"],not rec["passes_chemistry"],
            max(a["error_1"],a["error_2"]),a["lambda_eff"])


def run(job,suffix):
    tic=time.perf_counter()
    parent=HERE/"runs"/(job+suffix)
    base=json.loads((parent/"dfthc_math.json").read_text())
    path=parent/base["archive"]
    assert path.is_file() and base["input_sha256"]==PINS and digest(path)==base["archive_sha256"]
    assert not base["provisional_one_body"]
    folder=parent.with_name(parent.name+"_fixed")
    folder.mkdir(exist_ok=False)
    with np.load(path,allow_pickle=False) as archive:
        z=dict(archive)
    np.save(folder/"tree_edges.npy",z["tree_edges"])
    def log(tag,**values):
        entry=dict(tag=tag,elapsed_s=time.perf_counter()-tic,**values)
        line=json.dumps(entry,allow_nan=False)
        with (folder/"events.jsonl").open("a",encoding="utf-8") as f:
            print(line,file=f)
        print(line,flush=True)
    log("start",sources={p:digest(HERE/p) for p in ("feasible.py","readback.py")},
        parent=parent.name,parent_sha256=base["archive_sha256"],cpu_only=True,pid=os.getpid())
    f=FixedGap(z,official_m())
    assert abs(np.sqrt(f.e02)-base["official"]["error_2"])<1.e-10
    x=f.x0
    rng=np.random.default_rng(411)
    direction=rng.normal(size=len(x))
    direction/=np.linalg.norm(direction)
    def verify_grad():
        obj,grad=f.fg(x,.01987,500.)
        step=1.e-7
        numeric=(f.fg(x+step*direction,.01987,500.)[0]-f.fg(x-step*direction,.01987,500.)[0])/(2*step)
        diff=abs(numeric-grad@direction)/max(abs(numeric),1.e-10)
        log("check",error_mHa=1000*np.sqrt(f.e02),numeric=numeric,analytic=grad@direction,relative=diff)
        assert diff<.001
    verify_grad()
    pool=[]
    schedule=[(.01986,160.,240),(.01986,1600.,300),(.01986,16000.,300),
              (.01958,1800.,300),(.01958,18000.,360)]
    if f.r!=11:
        schedule=schedule[:3]
    worker=subprocess.Popen([sys.executable,"-B","-u",str(HERE/"readback.py"),"--stream"],
                            stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)
    try:
        for i,(target,penalty,limit) in enumerate(schedule):
            opt=minimize(f.fg,x,args=(target,penalty),method="L-BFGS-B",jac=True,
                         options=dict(maxiter=limit,ftol=1.e-14,gtol=1.e-9,maxcor=16,maxls=40))
            x=opt.x
            w,e2sq,_,smooth,_=f.evaluate(x)
            drift=float(np.max(abs((w-f.w0)@f.o[:,:,None])))
            assert drift<1.e-11
            stage=f"constraint_{i+1}"
            candidate=folder/"candidates"/stage
            candidate.mkdir(parents=True)
            test=candidate/"candidate.npz"
            np.savez(test,**{**z,"W":w,"H2_I":f.o+w.sum(1)})
            print(json.dumps(str(test.resolve())),file=worker.stdin,flush=True)
            rec=json.loads(worker.stdout.readline())
            assert rec["archive_sha256"]==digest(test)
            metrics=rec["official"]
            diff=abs(np.sqrt(e2sq)-metrics["error_2"])*1000
            assert diff<.0001 and abs(metrics["E_gap"]-base["official"]["E_gap"])<1.e-8
            rec.update(stage=stage,provisional_one_body=False,parent=parent.name,
                       parent_sha256=base["archive_sha256"],independent_error2_delta_mHa=diff)
            save(candidate/"dfthc_math.json",rec)
            pool.append(rec)
            log("constraint",phase=stage,target=target,rho=penalty,beta=BETA,smooth_tax=smooth,
                offset_drift=drift,steps=int(opt.nit),evals=int(opt.nfev),metrics=metrics,
                max_anchor_drift_mHa=diff,sha256=rec["archive_sha256"],status=opt.message)
            if rec["shape_target"]:
                break
            if i>=2 and not rec["target"]:
                break
    finally:
        worker.stdin.close()
        assert worker.wait()==0
    chosen=min(pool,key=rank)
    src=folder/"candidates"/chosen["stage"]/"candidate.npz"
    dest=folder/("submission.npz" if chosen["passes_chemistry"] else "candidate.npz")
    shutil.copyfile(src,dest)
    assert digest(dest)==chosen["archive_sha256"]
    chosen["archive"]=dest.name
    save(folder/"dfthc_math.json",chosen)
    save(folder/"report.json",dict(chosen,wall_s=time.perf_counter()-tic,cpu_only=True))
    log("done",metrics=chosen["official"],status=chosen["status"])


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run",choices=("R11","R10","R9","R9B"),required=True)
    cli.add_argument("--suffix",default="")
    args=cli.parse_args()
    if not all(c.isalnum() or c in "_-" for c in args.suffix):
        cli.error("Use a simple suffix")
    run(args.run,args.suffix)
