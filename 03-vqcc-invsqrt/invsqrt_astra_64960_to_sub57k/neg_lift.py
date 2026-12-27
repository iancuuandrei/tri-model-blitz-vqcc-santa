# SPDX-License-Identifier: Apache-2.0
"""Solve the signed quotient carry as a subtraction, preserving the low parity."""
from decisions import synth
from vendor.invsqrt_fk_minand_sb import encode,extract,Solver,evaluate
from core import *
from folded import correction
import json

def bounds():
    # For each T the possible carries are an inclusive interval. Its ends
    # suffice because the low summand ranges from 0 to 254 in steps of two.
    t=np.arange(-2048,2048)
    lut=correction()
    targets={}
    for lo in (0,254):
        u=(t<<8)+lut+lo
        for high,upper,v in zip(t,u>>8,u):
            if not -524288<=v<524288:continue
            if (v^high)<0:continue
            y=int(upper-high)
            for x in [int(high),int(upper)]:
                idx=(int((x^(x>>15))>>8)<<2)|(y&3)
                assert targets.setdefault(idx,y)==y
    return dict(sorted(targets.items()))
def solve():
    care=bounds()
    print('lift',care)
    ids=np.array(list(care));values=np.array(list(care.values()))
    args=[ids>>i&1 for i in range(5)]
    for mod in (0,1):
        res=(values-1) if mod else -values
        for bit in (2,3):
            y=(res>>bit)&1
            for k in range(1,5):
                p=synth(args,y,k,limit=2500)
                if p:print('direct',mod,bit,p,flush=True);break
        names={(tuple((int(i)>>k)&1 for k in range(5))):tuple((int(y)>>r)&1 for r in (2,3)) for i,y in zip(ids,res)}
        for gates in (3,4,5):
            cls,c=encode(names,5,2,gates)
            with Solver(name='cadical195',bootstrap_with=cls) as z:
                z.conf_budget(19000)
                if z.solve_limited():
                    p=extract({i for i in z.get_model() if i>0},c,5,2,gates)
                    assert all(evaluate(p,5,x)==y for x,y in names.items())
                    print('multi',mod,gates,p,flush=True)
                    (ROOT/'tmp'/f'signed_{mod}.json').write_text(json.dumps(p))
                    break
if __name__=='__main__':solve()
