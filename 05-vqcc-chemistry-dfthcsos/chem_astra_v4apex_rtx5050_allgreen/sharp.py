# SPDX-License-Identifier: Apache-2.0
"""FP64 fixed-H correction. Optimize the augmented column norm inside the measured gap boundary."""
import os
os.environ["CUDA_VISIBLE_DEVICES"]=""
import sys, json, argparse
import endgame as eg
from endgame import (np,t,HERE,Raw,SimpleNamespace,LogCPU,Checks,digest,dm,clock,archive,rotate,FixedGap,
                     minimize,savejson,rank)
from scipy.optimize import brentq

def sharpen(eng,z,cap=46.9449):
    raw,log=eng.raw,eng.log
    w=z["W"]
    offset=z["H2_I"]-w.sum(1)
    q=z["angle_words"]
    u=z["U"].reshape(-1,76)
    y=eg.tensor(u,w,eng.tie)
    base,_=eg.summary(raw,y,w,offset)
    gap=base["E_gap"]
    const=base["Lambda"]-dm.lambda_h2(w,offset)
    lim=.5*(cap**2/gap+gap)-const
    assert dm.lambda_h2(w,offset)<lim
    log("allowance",Lambda_h2_max=lim,slack=lim-dm.lambda_h2(w,offset),base=base)
    recs=[]
    xw,xo=w,offset
    for j,(eta,eps,n) in enumerate(((7.e-7,1.e-5,240),(3.8e-7,5.e-6,310),(2.e-7,2.e-6,330),(8.e-8,1.e-6,340))):
        f=FixedGap(dict(U=z["U"],W=xw,H2_I=xo+xw.sum(1)),raw.M)
        def merit(x):
            w,err2,ge,_,_=f.evaluate(x)
            a=np.hypot(w,eps)
            b=f.o+w.sum(1)
            c=np.hypot(b,eps)
            m=c+a.sum(1)
            gl=.5*m[:,None,:]*(w/a+(b/c)[:,None,:])
            gv=f.left.transpose(0,2,1)@(ge+eta*gl)@f.right
            return float(.25e6*(err2+eta*(np.sum(m**2)-4*lim))),1.e6*(gv*f.scale).ravel()
        if j==0:
            rng=np.random.default_rng(59)
            d=rng.standard_normal(f.x0.shape)
            d/=np.linalg.norm(d)
            h=5.e-8
            numeric=(merit(d*h)[0]-merit(-d*h)[0])/(2*h)
            analytic=merit(f.x0)[1]@d
            assert abs(numeric-analytic)<max(1.e-4,.001*abs(analytic))
            log("gradient",numeric=numeric,analytic=analytic)
        sol=minimize(merit,f.x0,jac=True,method="L-BFGS-B",options=dict(maxiter=n,maxcor=16,maxls=40,
            ftol=5.e-15,gtol=1.e-9))
        x=sol.x
        full=f.transform(x)
        delta=dm.lambda_h2(full,xo)-lim
        frac=1.
        if delta>0.:
            fun=lambda frac: dm.lambda_h2(f.transform(x*frac),xo)-lim
            frac=brentq(fun,0.,1.,xtol=1.e-12)
        w,err2,*_=f.evaluate(frac*x)
        assert np.max(abs((w-xw)@xo[:,:,None]))<1.e-10
        wp,op=rotate(w,xo,iters=350)
        if dm.lambda_h2(w,xo)<dm.lambda_h2(wp,op):
            wp,op=w,xo
        rec=archive(eng,f"augmented{j+1}",q[76:],wp,q[:76],op)
        got=rec["official"]
        assert abs(got["error_2"]-np.sqrt(err2))<1.e-9 and abs(got["E_gap"]-gap)<1.e-8
        assert got["lambda_eff"]<cap+1.e-7
        log("refit",eta=eta,eps=eps,steps=sol.nit,full_excess=delta,
            accepted_fraction=frac,mHa=1000*np.sqrt(err2),lambda_eff=got["lambda_eff"])
        recs.append(rec)
        xw,xo=wp,op
        if frac<.005: break
    return recs

def main(name,stage):
    prev=HERE/"runs"/name/stage
    rec=json.loads((prev/"best.json").read_text())
    path=prev/"candidates"/rec["stage"]/rec["archive"]
    assert rec["archive_sha256"]==digest(path)
    log=LogCPU(prev.parent/("sharp_"+stage))
    log("start",name=name,pid=os.getpid(),stage_name=stage,source=str(path.relative_to(HERE)),
        parent_sha256=digest(path),scripts={p.name:digest(p) for p in HERE.glob("*.py")})
    with np.load(path,allow_pickle=False) as data:
        z=dict(data)
    raw=Raw()
    r,b,c=z["W"].shape
    tie=np.arange(r*b).reshape(r,b)
    with Checks(log) as checks:
        eng=SimpleNamespace(raw=raw,tie=tie,edges=z["tree_edges"],checks=checks,log=log)
        recs=sharpen(eng,z)
        best=min(recs,key=rank)
        savejson(log.path/"best.json",best)
        if best["pruning_gate"]:
            from prune import prune
            prune(eng,best)
    assert not t.cuda.is_initialized()
    log("done",metrics=best["official"],status=best["status"])
    savejson(log.path/"report.json",dict(name=name,shape=[r,b,c],parent_sha256=digest(path),best=best,
                    published=[],wall_s=clock()-log.t0,device="cpu"))

if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("name",choices=eg.STEMS)
    cli.add_argument("stage",choices=("endgame","endgame_rescue","endgame_basin"))
    args=cli.parse_args()
    main(args.name,args.stage)
