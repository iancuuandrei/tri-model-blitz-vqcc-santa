# SPDX-License-Identifier: Apache-2.0
"""Search complement orientations whose constant phase is absorbable by a T-grid shift."""
from angle_certificate import *
from rotation_lp import fit,charge
from basis_search import solve_slice
from pathlib import Path
C=1<<61
def main():
    a,e,t,u,inds=matrix()
    data=json.loads(DEST.read_text())
    pool=np.unique(np.r_[np.arange(512),np.argpartition(t-np.abs(e),800)[:800],np.linspace(0,N-1,200,dtype=int)])
    special=json.loads((ROOT/'analysis/unwrap_bias.json').read_text())
    width=special['sum_bounds']
    print('elements',len(u),'grid minus total',C-sum(u),'sum bound',width,flush=True)
    order=np.argsort(np.asarray(u,dtype=np.int64))
    best=38906787
    trials=[]
    # Sort from least to most significant. Orientations are subsets of the 33 masks.
    for j in [0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,24,32,63,64,127,128,255,256,511,512,1023,2047,4095,8191]:
        for negate in (True,False):
            if not j and not negate:continue
            flip=np.zeros(len(u),bool)
            flip[order]=np.array([bool((j>>i)&1)^negate for i in range(len(u))])
            offset=(C if negate else 0)-sum(b for b,f in zip(u,flip) if f)
            if abs(offset)>width:continue
            X=a[:,pool].copy()
            X[flip]^=1
            ub=solve_slice(X,e[pool]+offset,t[pool])
            rec=dict(index=j,invert_all=negate,bias=offset,bound=ub)
            trials.append(rec)
            if ub<best+5:
                print(j,negate,'no',ub,flush=True)
                continue
            alt=a.copy()
            alt[flip]^=1
            res,_=fit(alt,e+offset,t,seed=pool,stop_if_infeasible=True)
            print('fit',j,negate,res,flush=True)
            rec['fit']=res
            if res.get('margin',-1)>best:
                best=res['margin']
                angles=[(-v if f else v)+d for v,f,d in zip(u,flip,res['delta'])]
                report=dict(base=sha(SOURCE),margin=best,direct_T_sign_flip=negate,flip=flip.tolist(),units=angles,
                            synthesis=charge(33,best))
                (ROOT/'analysis/orientation_best.json').write_text(json.dumps(report,indent=2))
    (ROOT/'analysis/orientation_trials.json').write_text(json.dumps(trials,indent=2))
    print('best',best)
if __name__=='__main__':main()
