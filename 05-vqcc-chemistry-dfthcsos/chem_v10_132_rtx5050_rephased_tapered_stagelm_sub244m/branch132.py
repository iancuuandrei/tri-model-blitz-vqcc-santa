# SPDX-License-Identifier: Apache-2.0
"""Branch at the last accepted pair. Retain the grid and jointly fit one-body offsets."""
from pair132 import *
from joint1 import joint
def balance(p,state,rec,limit=17.8):
    x,e,w,o,L,spec=state
    stop=min(L)*5
    u=decode(x[N:],e).reshape(*w.shape[:2],N)
    Y=tensor(u,w)
    trials=[]
    best=None
    for mu in [.0002,.00035,.00016,.00012,.00025,.00009]:
        a,off,details=joint(p.chem,x,e,w,o,stop,mu,350)
        wc,oc=co.gap_retract(p.chem,Y,w,off)
        m,H=co.summary(p.chem,tensor(u,wc),wc,oc)
        a,d=refine(H,a,e,stop,320)
        err=p.error(gpu(u),gpu(wc))
        trial=dict(raw=details,e1=d,e2=err,**m)
        trials.append(trial)
        # Keep a Pareto point with headroom on both gates.
        score=max(d/18,err/limit)+.002*err
        if best is None or score<best[0]:best=(score,a,wc,oc,trial)
        if d<16.0 and err<=limit:break
    score,a,wc,oc,trial=best
    xx=x.copy();xx[:N]=a
    rec=rec.copy()
    rec.update(e_c=trial['e2'],e1_partial=trial['e1'],lambda_eff=trial['lambda_eff'],E_gap=trial['E_gap'],Lambda=trial['Lambda'],joint_trials=trials,origin=rec['name'])
    return (xx,e,wc,oc,L,spec),rec
def fork(p,flag,src,k):
    for i in range(k+1):
        key=flag+'_k'+str(i)
        if (ROOT/'waves'/f'{key}.npz').exists():continue
        state,row=load(src+'_k'+str(i))
        if i==k:state,row=balance(p,state,row)
        else:row['shared_anchor']=row['name']
        persist(key,state,row)
def main_branch():
    p=Problem()
    for flag in sys.argv[1:]:
        if flag=='J1':
            fork(p,'J1','P1',3)
            chain(p,'J1',15,[(12,12)]*4+[(20,12)]*3)
        elif flag=='P2':
            chain(p,'P2',15,[(12,12)]*3+[(16,12)]+[(20,12)]*3,('J1',3))
        else:raise ValueError(flag)
if __name__=='__main__':
    try:main_branch()
    except Exception:
        import traceback
        traceback.print_exc()
        failed=True
    else:failed=False
    done(t,'branch_'+'_'.join(sys.argv[1:]))
    if failed:raise SystemExit(1)

