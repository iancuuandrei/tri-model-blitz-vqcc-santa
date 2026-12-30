"""Independent orchestration of the b=9 shifted-divisor block.
The agent's default bench only lists b=7,8. Re-run the passing b=9
configuration without editing that bench or the control.
"""
from pathlib import Path
import numpy as np
import sys,json
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'grid_pade'))
import reversible_bench as b

def recheck(cap):
    x=np.arange(4,4+16384,dtype=np.int64)
    k,n,q,d,g=b.inputx(x)
    s,_=b.M.div1(q,g)
    D=b.M.div2_dividend(s,k*0)
    try:c,dw,qw,extra,pw=b.build_div2_shifted(9,f2=2,cap=cap,d_bits=18)
    except (ValueError,AssertionError) as ex:
        if cap!=42 or 'clean wires' not in str(ex):raise
        return dict(cap=cap,error=str(ex))
    scale=(d<<9)+((-D+128)>>8)
    expect=b.div2_shifted_mux(D,scale,9,f2=2)
    sim=b.K.Sim(len(x),cap,seed=33017)
    sim.set_word(dw,D);sim.set_word(qw,q-128);sim.set_word(extra,scale&1023)
    start=sim.q.copy()
    sim.run(c.ops)
    assert np.array_equal(sim.get_word(pw,True),expect)
    assert not sim.q[c.free].any()
    undo=c.rev(c.ops);sim.run(undo)
    assert np.array_equal(sim.q,start) and not sim.sign.any() and not sim.ang.any()
    f=c.toffolis_exp();r=c.toffolis_exp(undo)
    return dict(cap=cap,peak=c.peak,width=9,f2=2,inputs=len(x),forward=f,reverse=r,total=f+r,errors=0)
if __name__=='__main__':
    check=[recheck(n) for n in (42,43,44)]
    print(check);(here/'pade.json').write_text(json.dumps(check,indent=2)+'\n')
