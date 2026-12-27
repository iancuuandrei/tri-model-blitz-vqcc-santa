# SPDX-License-Identifier: Apache-2.0
"""Bounded coupled rank, precision and reversible lookup ablations."""
import json
from pathlib import Path
import numpy as np
from search import get_data,factors,residual,encode,decode,unit,leverages,compress,layout_cost,summary
from quartets import initial,quantize
from training import apply_plan

def main():
    data=get_data()
    u,w,o,e=(data[n] for n in ('u','w','o','edges'))
    prog=[]
    def record(label,u,w,o,**kw):
        x=factors(u,w)
        err=float(np.linalg.norm(residual(data,x)))
        r,b,c=w.shape
        row=dict(label=label,R=r,B=b,C=c,L=r*b,error_2=err,
                 **summary(data,x,w,o),**kw)
        prog.append(row)
        print(label,r,b,c,err,flush=True)
        Path("sweep.json").write_text(json.dumps(prog,indent=2))
    dev,cp=leverages(u,w)
    order=np.argsort(-dev,axis=1)
    take=np.arange(len(u))[:,None]
    for b in (59,58,56):
        ix=order[:,:b]
        record("uniform B cutoff",u[take,ix],w[take,ix],o)
    # Removal of weak leaves makes their rotations irrelevant, but the
    # official state-prep model still charges the entire rectangular tensor.
    for count in (5,20,50,100):
        wt=w.copy()
        idx=np.argsort(dev.ravel())[:count]
        wt.reshape(-1,60)[idx]=0
        record("nonuniform weak leaf cutoff",u,wt,o,removed=count)
    groups=np.argsort(-np.linalg.norm(cp,axis=1))[:-1]
    record("remove lightest group",u[groups],w[groups],o[groups])
    for c in (24,26,28,30,32,36,60):
        wc,oc,ranks=compress(u,w,o,c,0)
        record("copy projection",u,wc,oc,effective_columns=int(ranks.sum()))
    for b in (10,11,12):
        uq=unit(decode(encode(u,e,b),e,b)).reshape(u.shape)
        record("log tree rounding",uq,w,o,bits=b)
    for bits,tag,style in [(12,(0,1,3,4),6),(12,(0,2,2,4),6),(12,(0,2,3,4),6),
                           (11,(0,1,1,2),6),(12,(0,1,2,3),1)]:
        g,r=initial(u,w,e,tag,bits,style)
        orig=apply_plan(u,g,r)
        wt=apply_plan(w,g,r)
        _,cp=leverages(orig,wt)
        z=quantize(orig,cp,e,bits,tag)
        uq=unit(decode(z[76:],e,bits)).reshape(u.shape)
        record("four-face rounding",uq,wt,o[g],sync=tag,bits=bits,style=style)
    # Compute exact state-preparation costs and compare them at fixed
    # logical lookup designs. Only verified.json and verified_quad.json
    # ever count as pass evidence.
    estimates=[]
    for label,filename,wfile in [("pair","selected.json","candidate.npz"),("quartet","quartet.json","quartet.npz")]:
        cfg=json.loads(Path(filename).read_text())
        with np.load(wfile,allow_pickle=False) as cand:
            r,b,c=cand["W"].shape
        j=3 if label=="quartet" else 5
        a=layout_cost(r,b,c,12,j,sum(cfg["costs"]),116-j*12)
        estimates.append(dict(design=label,**a,J=j,angle_T=2*sum(cfg["costs"]),
                              estimated_score=a["qubits"]*a["toffoli"]*cfg["lambda_eff"]))
    Path("analysis.json").write_text(json.dumps(dict(metrics=prog,plans=estimates),indent=2))
if __name__=="__main__":
    main()
