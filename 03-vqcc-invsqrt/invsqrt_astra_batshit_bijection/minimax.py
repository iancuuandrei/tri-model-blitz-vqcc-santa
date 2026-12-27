# SPDX-License-Identifier: Apache-2.0
"""Slope correction with no cubic circuit. Optimize the directly emitted head per d."""
from reciprocal import table, mathematical, emit, N, ROOT, K, np, json, reference
from scipy.optimize import linprog, OptimizeWarning
import math,warnings
S=1<<38

def solve(lo,hi):
    # All pairs of inequalities for a given d have the same normal after
    # scaling by 2^(10-k). Only the two tightest constraints survive.
    n=len(lo)
    A=np.column_stack((np.vstack((-np.eye(n),np.eye(n))),np.ones(2*n)))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore",OptimizeWarning)
        lp=linprog(np.r_[np.zeros(n),-1.0],A_ub=A,b_ub=np.r_[-lo,hi]/S,
                   bounds=(None,None),method="highs-ds",options={"threads":1,"parallel":False})
    assert lp.success
    b=(lo+hi+S)//(2*S)
    optimum=np.min(hi-lo)/(2*S)
    assert abs(optimum+lp.fun)<1e-7
    return b,dict(continuous=float(optimum),integer=float(np.minimum(S*b-lo,hi-S*b).min()/S))

def study():
    opts=[(7,12,13,True,p,True) for p in (27,28,29)]+[(8,10,13,True,27,False),(9,8,15,True,27,False)]
    bounds={a:(np.full(1<<a[0],-(1<<61),np.int64),np.full(1<<a[0],1<<61,np.int64)) for a in opts}
    def batches():
        for start in range(1,N+1,65536):
            x=np.arange(start,min(start+65536,N+1),dtype=np.int64)
            truth,tol=reference(x)
            yield x,truth,tol
    for x,truth,tol in batches():
        for a in opts:
            pred,k,_=mathematical(x,*a)
            err=(pred-truth).view(np.int64)
            idx=(np.sqrt(x<<(k*2)).astype(np.int64)>>(10-a[0]))-(1<<a[0])
            L,U=bounds[a]
            np.maximum.at(L,idx,(-tol-err)<<(10-k))
            np.minimum.at(U,idx,(tol-err)<<(10-k))
    reports=[]
    for a in opts:
        b,cert=solve(*bounds[a])
        _,H=table(a[0],a[2],a[4],a[5])
        assert min(H+b)>=0 and max(H+b)<1<<26
        c,counts=emit(*a,b)
        x=np.r_[np.arange(1,258),np.random.default_rng(625).integers(1,N+1,1500)]
        truth,_,_=mathematical(x,*a,b)
        s=K.Sim(len(x),c.peak)
        s.set_word(range(22),x)
        s.run(c.ops)
        assert np.array_equal(s.get_word(range(22)),x) and not s.q[22:].any()
        assert not s.sign.any() and np.array_equal(truth,s.ang)
        reports.append(dict(args=a,**counts,bias=b.tolist(),optimum=cert,margin=1<<62,failures=0,max_ratio=0))
        print(a,counts,cert,flush=True)
    for x,truth,tol in batches():
        for r in reports:
            val,k,_=mathematical(x,*r['args'],np.array(r["bias"]))
            err=np.abs((val-truth).view(np.int64))
            margin=tol-err
            j=int(margin.argmin())
            if int(margin[j])<r["margin"]:
                r.update(margin=int(margin[j]),worst_margin_x=int(x[j]))
            ratio=err/tol
            j=int(ratio.argmax())
            if float(ratio[j])>r["max_ratio"]:
                r.update(max_ratio=float(ratio[j]),worst_ratio_x=int(x[j]))
            r["failures"]+=int((margin<0).sum())
    for r in reports:
        if r["margin"]>0:
            eps=math.pi*r["margin"]/((1<<64)*r["nrot"])
            r["expected_score"]=r["Q"]*(r["total"]+(r["nT"]+r["nrot"]*(.56*math.log2(1/eps)+5.3))/4)
        print(r['args'],r['failures'],r['max_ratio'],r.get('expected_score'),flush=True)
    (ROOT/"analysis/minimax.json").write_text(json.dumps(dict(inputs=N,models=reports),indent=2)+"\n")

if __name__=="__main__":
    study()
