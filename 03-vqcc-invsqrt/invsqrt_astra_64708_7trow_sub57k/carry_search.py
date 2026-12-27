# SPDX-License-Identifier: Apache-2.0
from quot import *
from decisions import synth
import scheduler as CP

def lift_inputs():
    P=np.arange(-262144,262144)
    T=P>>7
    U=2*P+spec(8,13,4,-4,0)[T+2048]
    keep=(U<524288)&(U>=-524288)&((U^P)>=0)
    U=U[keep];T=T[keep];B=U>>8
    C=B-T
    ws=(C&3)|(((T^(T>>15))>>8)<<2)
    ys=(-C>>2)&3
    wt=(C&3)|(((B^(B>>15))>>8)<<2)
    both=np.r_[ws,wt]; goal=np.r_[ys,ys]
    x,idx,inv=np.unique(both,return_index=True,return_inverse=True)
    assert np.all(goal[idx][inv]==goal)
    return [x>>i&1 for i in range(5)],goal[idx]
def liftgen():
    xs,val=lift_inputs()
    from invsqrt_fk_minand_sb import encode,extract,Solver,evaluate as check
    tt={tuple(int(a[j]) for a in xs):((int(y)&1),int(y)>>1) for j,y in enumerate(val)}
    for k in [3,4]:
        clauses,coef=encode(tt,5,2,k)
        with Solver(name='cadical195',bootstrap_with=clauses) as so:
            so.conf_budget(30000)
            if so.solve_limited():
                p=extract({i for i in so.get_model() if i>0},coef,5,2,k)
                assert all(check(p,5,a)==b for a,b in tt.items())
                if CP.schedule_acc(p,5,3):
                    print('lift',k,p,flush=True)
                    return p
    raise RuntimeError('lift failed')
