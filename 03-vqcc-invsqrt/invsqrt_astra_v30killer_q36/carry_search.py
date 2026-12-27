# SPDX-License-Identifier: Apache-2.0
from quot import *
from decisions import synth
import scheduler as CP

def lift_inputs():
    P=np.arange(-262144,262144)
    T=P>>7
    U=2*P+spec(8,13,4,-4,0)[T+2048]
    keep=(U<524288)&(U>=-524288)
    U=U[keep];T=T[keep];B=U>>8
    C=B-T
    ws=(C&3)|(((T^(T>>15))>>8)<<2)
    ys=(C>>2)+1
    wt=(C&3)|(((B^(B>>15))>>8)<<2)
    both=np.r_[ws,wt]; goal=np.r_[ys,ys]
    x,idx,inv=np.unique(both,return_index=True,return_inverse=True)
    assert np.all(goal[idx][inv]==goal)
    return [x>>i&1 for i in range(5)],goal[idx]
def liftgen():
    xs,val=lift_inputs()
    from invsqrt_fk_minand_sb import encode,extract,Solver,evaluate as check
    tt={tuple(int(a[j]) for a in xs):((int(y)&1),int(y)>>1) for j,y in enumerate(val)}
    for k in [5,6]:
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
def carry_rows():
    w,z,one=carries()['c1']
    idx=np.array([i for i in range(one.bit_length()) if one>>i&1])
    xs=[np.array([a>>int(i)&1 for i in idx]) for a in w]
    y=np.array([z>>int(i)&1 for i in idx])
    return xs,y
def gen():
    p=liftgen()
    (ROOT/'tmp'/'lift.json').write_text(json.dumps(p))
    xs,y=carry_rows()
    for b in [0,1]:
        sel=xs[1]==b
        order=[6,5,4,3,2,0]
        for k,r,limit in [(4,3,24000),(5,4,40000),(6,4,50000),(7,4,50000)]:
            p=synth([xs[i][sel] for i in order],y[sel],k,limit,internal=r,seed='glucose4')
            if p is not None:
                print('part',b,k,p,flush=True)
                (ROOT/'tmp'/f'carry{b}.json').write_text(json.dumps(p));break
            print('miss',b,k,flush=True)
if __name__=='__main__':gen()

