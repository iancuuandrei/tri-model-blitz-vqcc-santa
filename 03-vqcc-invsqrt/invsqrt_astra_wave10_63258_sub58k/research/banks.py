# SPDX-License-Identifier: Apache-2.0
"""Exhaustive carry-bank microbenchmark and exact area tradeoffs, no full competitor input."""
from pathlib import Path
import sys,json
R=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(R/'src'))
from core import *
from build import make
from oracle import config
from prefix import solve

def full(C):
    t=Tape(36);t.tag('isolated')
    t.alloc(14-C)
    source=[ONE]+list(range(10,17))+[ONE]
    target=list(range(10))
    row(t,17,source,target)
    f=t.ops;g=t.rev(f)
    count=1<<18
    for i in range(0,count,8192):
        x=np.arange(i,i+8192,dtype=np.int64)
        sim=K.Sim(len(x),36,seed=1+i)
        sim.set_word(range(18),x);orig=sim.q.copy()
        expected=(x+(2*(x>>17)-1)*(257+2*((x>>10)&127)))&1023
        sim.run(f)
        assert np.array_equal(expected,sim.get_word(target))
        assert np.array_equal(sim.q[10:],orig[10:])
        sim.run(g)
        assert np.array_equal(orig,sim.q) and not sim.sign.any()
    return dict(clean=C,forward=t.toffolis_exp(f),reverse=t.toffolis_exp(g),
                static_reverse=t.toffolis(g),input_count=count,data_failures=0,
                sampled_sign_failures=0)

def alternatives():
    c,d=make(config('root'))
    rows=[r for r in d['rows'] if r[0]=='BM_TAIL']
    tails=[]
    for C in (3,4):
        cost=[]
        for _,tgt,src,cin,*_ in rows:
            x=Tape(36);x.tag('tail')
            x.free=sorted(set(range(36))-set(tgt)-set(src)-{cin})[:C]
            x.live=36-C
            plus(x,src,tgt,cin)
            cost.append(x.toffolis_exp(x.rev(x.ops)))
        tails.append(dict(clean=C,rows=cost,total=sum(cost)))
    rows=[r for r in d['rows'] if r[0]=='DIV2']
    div2=[]
    for j,(_,tgt,src,cin,n,C,f,r) in enumerate(rows,2):
        assert j<=17
        for extra in (0,1,2):
            x=Tape(36);x.tag('div2')
            x.free=sorted(set(range(36))-set(tgt)-set(src)-{cin})[:C+extra]
            x.live=36-C-extra
            plus(x,src,tgt,cin)
            price=x.toffolis_exp(x.rev(x.ops))
            if extra==0:
                assert r==price
                div2.append(dict(j=j,available=C,baseline=r))
            else:div2[-1]['one_more' if extra==1 else 'two_more']=price
    return tails,div2

def rank(items):
    basis=[]
    for w in items:
        if solve(basis,w) is None:basis.append(w)
    return len(basis)

def norm():
    # Keep the existing linear realization of the switch predicates.
    binary=[sum(1<<j for j in range(d,11,d)) for d in (1,2,4,8)]
    acts=[sum(1<<j for j in terms) for _,_,_,terms in norm_root.NET11]
    combined=rank(binary+acts)
    # P10, indicating 20 high zeros, has an affine factor on the
    # allowed domain due to the missing 11 top pair. On the x21=0
    # subcube all 19 higher bits relative to the low pair can vary.
    return dict(binary_rank=rank(binary),switch_rank=rank(acts),joint_rank=combined,
                additional_nonlinear_coordinates=combined-rank(binary),
                even_switches=len(norm_root.NET11),short_odd_switches=len(norm_root.NET10),
                threshold_and_leading_bit_products=19)
full_rows=[full(C) for C in (2,3,4,5,6,7)]
tails,d2=alternatives()
gap=12*(full_rows[1]['reverse']-full_rows[2]['reverse'])+tails[0]['total']-tails[1]['total']
summary=dict(full=full_rows,main_tail=tails,extra_sign_break_even=gap,
             div2_raw_undo=d2,
             div2_one_more_saving=sum(v['baseline']-v['one_more'] for v in d2),
             div2_two_more_saving=sum(v['baseline']-v['two_more'] for v in d2),
             normalization=norm())
print(summary)
(R/'logs/banks.json').write_text(json.dumps(summary,indent=2)+'\n')

