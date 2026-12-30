# Modified 2026 by V7-APEX contributors.
# SPDX-License-Identifier: Apache-2.0
"""CPU-only V5-APEX finalization. A second process performs every official readback."""
import os
if __name__=="__main__": __import__("cpu_slot90").acquire()
os.environ["CUDA_VISIBLE_DEVICES"]="-1"
import sys, shutil, argparse, gc
from types import SimpleNamespace
from physics import (np,json,HERE,N,STEP,AIM,Raw,dm,clock,digest,js,savejson,tensor,summary,layout,
                     angles,words,decode,unpack,Checks,soften,gap_retract,rotate,one_grid,polish_one,
                     absorb_one,active_offsets,FixedGap,gauge)
from scipy.optimize import minimize
from working_set import peak_rss,limit_rss
STEMS=dict(Ds="base_11_127_37_shl",As="base_11_127_42_shl",Aq="base_11_127_42_q64",A="base_11_127_42",B="base_10_127_43",C="base_9_127_48",K="base_9_127_45",J="base_11_127_36",D="base_11_127_37",E="base_11_127_39",F="base_12_111_44")
class LogCPU:
    def __init__(self,path):
        self.path=path
        path.mkdir(exist_ok=False,parents=True)
        self.t0=clock()
    def __call__(self,tag,stage=False,**kw):
        line=json.dumps(dict(tag=tag,peak_host_bytes=peak_rss(),elapsed_s=clock()-self.t0,**kw),default=js,allow_nan=False)
        with open(self.path/"events.jsonl","a",encoding="utf-8") as f: print(line,file=f)
        print(line,flush=True)

def archive(eng,tag,q,w,one,o):
    full=np.concatenate([one,q])
    z,s=gauge(full,eng.edges)
    before,after=decode(full,eng.edges),decode(z,eng.edges)
    diff=float(abs(before*s[:,None]-after).max())
    assert diff<1.e-13 and np.all(z>>6==((z>>5)&1))
    eng.log("canonical",phase=tag,max_vector_diff=diff,identical_top_pairs=int(np.all((z>>6)==((z>>5)&1),axis=0).sum()),
            changed_words=int((full!=z).sum()),row_sign_flips=int(np.sum(s<0)))
    return eng.checks.trial(eng,tag,z[N:],w,z[:N],o)

def read_candidate(eng,rec):
    path=eng.checks.path/rec["stage"]/rec["archive"]
    assert digest(path)==rec["archive_sha256"]
    with np.load(path,allow_pickle=False) as store:
        z=dict(store)
    assert np.array_equal(z["tree_edges"],eng.edges)
    return z

def fit_row_offsets(eng,q,w):
    raw,tie,edges,log=eng.raw,eng.tie,eng.edges,eng.log
    u=decode(q,edges)
    y=tensor(u,w,tie)
    o0,_=raw.offsets(y,w,steps=4000)
    grid_err=1000*np.linalg.norm(y.T@y-raw.M)
    log("grid",e2_mHa=grid_err,dual=summary(raw,y,w,o0)[0])
    records=[]
    # Prefer low kappa to reduce the gap-correction cost. Each subsequent
    # grid fits a softer spectrum if the one-body limit is tighter.
    for j,kappa in enumerate((.025,.055,.10,.155,.20,.235)):
        o=soften(raw,y,o0,kappa)
        wh,oh=gap_retract(raw,y,w,o)
        yh=tensor(u,wh,tie)
        h=raw.base-unpack(oh.ravel()@yh)
        q1=one_grid(h,edges,share=.082 if j<2 else .057,inner=56)
        q1,rows,err=polish_one(h,q1,edges,rounds=15)
        was=err
        if err>.01925:
            oh=absorb_one(raw,yh,wh,oh,rows,cut=.01925)
        os1=active_offsets(raw,yh,wh,oh,rows,cut=.01935)
        wf,of=gap_retract(raw,yh,wh,os1)
        wf,of=rotate(wf,of,iters=180)
        yf=tensor(u,wf,tie)
        h=raw.base-unpack(of.ravel()@yf)
        q1,rows,err=polish_one(h,q1,edges,rounds=6)
        rec=archive(eng,f"finish{j+1}",q,wf,q1,of)
        log("polish",kappa=kappa,initial_e1_mHa=1000*was,metrics=rec["official"])
        records.append(rec)
        if err<.01966 and rec["official"]["lambda_eff"]<min(46.942,rec["lambda_cap"]-.00025) and rec["official"]["error_2"]*1000<grid_err+.055:
            break
    return records

def rank(rec):
    a=rec["official"]
    return (a["error_1"]>=.02000 or a["lambda_eff"]>rec["lambda_cap"],
            not rec["shape_target"],not rec["gate"],not rec["passes_chemistry"],
            a["error_2"],a["lambda_eff"],a["error_1"])

def constrained(eng,parent,cap=46.93485,tag="null"):
    """FP64 refinement in the null space of the offsets with a measured normalization bound."""
    z=read_candidate(eng,parent)
    raw,log=eng.raw,eng.log
    f=FixedGap(z,raw.M)
    a=parent["official"]
    assert abs(np.sqrt(f.e02)-a["error_2"])<1.e-10
    q=z["angle_words"]
    x=f.x0
    offset=f.o
    gap=a["E_gap"]
    const=a["Lambda"]-dm.lambda_h2(f.w0,offset)
    def energy(w,o=offset):
        return np.sqrt(gap*(2*(const+dm.lambda_h2(w,o))-gap))
    def merit(z,eta):
        w,e2sq,ge,v,g=f.evaluate(z)
        gz=f.left.transpose(0,2,1)@(ge+eta*g)@f.right
        return float((.25*e2sq+eta*v)*1.e6),(gz*f.scale).ravel()*1.e6
    rng=np.random.default_rng(58)
    d=rng.standard_normal(len(x))
    d/=np.linalg.norm(d)
    f0,g=merit(x,1.e-6)
    num=(merit(x+1.e-7*d,1.e-6)[0]-merit(x-1.e-7*d,1.e-6)[0])/2.e-7
    log("null_check",numeric=num,analytic=g@d,initial_lambda=energy(f.w0),parent=parent["archive_sha256"])
    assert abs(num-g@d)<max(abs(num)*.001,2.e-6)
    recs=[]
    if energy(f.w0)>cap:
        return recs
    for j,(eta,steps) in enumerate(((1.e-6,265),(1.6e-7,340),(3.0e-8,415),(6.e-9,420))):
        opt=minimize(merit,x,args=(eta,),jac=True,method="L-BFGS-B",
                    options=dict(maxiter=steps,ftol=1.e-14,gtol=1.e-9,maxcor=16,maxls=40))
        next_x=opt.x
        full=f.transform(next_x)
        full_rate=energy(full)
        frac=1.
        if full_rate>cap:
            lo,hi=0.,1.
            for _ in range(32):
                mid=(lo+hi)*.5
                test=f.transform(x+mid*(next_x-x))
                if energy(test)<=cap:
                    lo=mid
                else:
                    hi=mid
            frac=lo
        x=x+frac*(next_x-x)
        w,e2sq,_,smooth,_=f.evaluate(x)
        assert np.max(abs((w-f.w0)@offset[:,:,None]))<1.e-11
        wp,op=rotate(w,offset,iters=140)
        if energy(wp,op)>energy(w,offset):
            wp,op=w,offset
        if getattr(eng,"keep_words",False):
            # Canonical words on a zero-amplitude branch may carry a loader
            # parity. Keep them exactly in a weight-only continuation.
            assert np.array_equal(q>>6,(q>>5)&1)
            rec=eng.checks.trial(eng,f"{tag}{j+1}",q[N:],wp,q[:N],op)
        else:
            rec=archive(eng,f"{tag}{j+1}",q[N:],wp,q[:N],op)
        got=rec["official"]
        assert abs(np.sqrt(e2sq)-got["error_2"])<1.e-9 and abs(got["E_gap"]-gap)<1.e-8
        assert got["lambda_eff"]<=cap+1.e-7
        log("null_polish",eta=eta,steps=opt.nit,evals=opt.nfev,full_lambda=full_rate,
            fraction=frac,smooth_tax=smooth,metrics=got)
        recs.append(rec)
        if getattr(eng,"keep_words",False) and got["error_2"]<.01991: break
        if frac<1. or (got["error_2"]>.02040 and j>=1):
            break
    return recs

def publish(eng,rec,name):
    assert rec["passes_chemistry"] and rec["gate"]
    src=eng.checks.path/rec["stage"]/rec["archive"]
    dst=HERE/name
    assert not dst.exists()
    shutil.copyfile(src,dst)
    assert digest(dst)==rec["archive_sha256"]
    check=eng.checks.verify(dst,dict(e1_mHa=rec["official"]["error_1"]*1000,
        e2_mHa=rec["official"]["error_2"]*1000,**{k:rec["official"][k] for k in ("Lambda","E_gap","lambda_eff")}))
    assert check["gate"] and check["canonical"] and check["official"]==rec["official"]
    savejson(dst.with_suffix(".json"),dict(check,source=str(src.relative_to(HERE))))
    eng.log("released",archive=name,sha256=digest(dst),metrics=rec["official"])

def run(name,stage="lock",suffix=""):
    prev=HERE/"runs"/name/stage
    if suffix=='_shl':
        report=dict(status='first',best='SHL320',candidate_sha256=json.loads((prev/'candidates'/'SHL320'/'dfthc_math.json').read_text())['archive_sha256'])
    else:
        report=json.loads((prev/"report.json").read_text())
    if report['status']=='probed':
        report['best']='probe_'+report['best']
        receipt=json.loads((prev/"candidates"/report["best"]/"dfthc_math.json").read_text())
        report['candidate_sha256']=receipt['archive_sha256']
    path=prev/"candidates"/report["best"]/"candidate.npz"
    assert digest(path)==report["candidate_sha256"]
    log=LogCPU(prev.parent/("endgame"+suffix))
    log("start",name=name,pid=os.getpid(),stage_name=stage,source=str(path.relative_to(HERE)),
        parent_sha256=digest(path),scripts={p.name:digest(p) for p in HERE.glob("*.py")})
    with np.load(path,allow_pickle=False) as z:
        q=z["angle_words"][N:]
        edges=z["tree_edges"]
        w=z["W"]
    raw=Raw()
    raw.dual()
    tie=layout(len(w),w.shape[1])
    with Checks(log) as checks:
        eng=SimpleNamespace(raw=raw,tie=tie,edges=edges,log=log,checks=checks)
        records=fit_row_offsets(eng,q,w)
        best=min(records,key=rank)
        cap=best["lambda_cap"]-.00012
        records+=constrained(eng,best,cap=cap)
        best=min(records,key=rank)
        if best["official"]["lambda_eff"]<cap-1e-6 and best["official"]["error_2"]<.02065:
            from sharp import sharpen
            records.extend(sharpen(eng,read_candidate(eng,best),cap=cap))
        best=min(records,key=rank)
        savejson(log.path/"best.json",best)
        stem="submission_"+STEMS[name]
        released=[]
        if best["gate"]:
            fn=stem+suffix+".npz"
            publish(eng,best,fn)
            released.append(fn)
            from certify import verify_release
            verify_release(HERE/fn,check_base=True,rec=json.loads((HERE/fn).with_suffix(".json").read_text()))
        assert "torch" not in sys.modules
        report=dict(name=name,shape=list(w.shape),parent_sha256=digest(path),best=best,
                    published=released,wall_s=clock()-log.t0,device="cpu")
        savejson(log.path/"report.json",report)
        log("done",metrics=best["official"],status=best["status"],published=released)

if __name__=="__main__":
    limit_rss(1480)
    cli=argparse.ArgumentParser()
    cli.add_argument("name",choices=STEMS)
    cli.add_argument("--stage",default="lock")
    cli.add_argument("--suffix",default="")
    a=cli.parse_args()
    assert a.suffix.replace("_","").isalnum() or not a.suffix
    assert a.stage.isalnum()
    run(a.name,a.stage,a.suffix)




