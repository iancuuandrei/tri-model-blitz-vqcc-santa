# SPDX-License-Identifier: Apache-2.0
"""Restrict the R2 group compiler to each odd residual length for the R3 representation."""
import random,json
from three_factor import BASE
from plan_fusion import neon,price_and_space
from fused import decode
def compile_all():
    out=[];gain=0
    for m in range(33,0,-2):
        price=1164 if m==33 else 42*(m-1)
        best=dict(T=price,HMR=99999,scratch=36,plan=None)
        if m>1:
            for j in range(3):
                rng=random.Random(40000+100*m+j)
                t,_,tape=neon["compile_step_tape"](m-1,3,rng)
                info=price_and_space(tape,m-1)
                assert t==info['T'] and info['scratch']<=36
                if (t,info['HMR'])<(best['T'],best['HMR']):best=dict(**info,plan=tape)
        out.append(dict(m=m,prior=price,**best))
        gain+=4*(price-best["T"])
        print(m,price,best["T"],flush=True)
    (BASE/'receipts'/'update4.json').write_text(json.dumps({"PROJECTED":dict(levels=out,gain=gain)},indent=1)+"\n",encoding="utf-8")
    print("PROJECTED update gain",gain)
def plans():
    t=json.loads((BASE/'receipts'/'update4.json').read_text())["PROJECTED"]["levels"]
    a={}
    for v in t:
        m=v['m']
        if v['plan'] is not None:
            v['plan']=decode(v['plan']);metrics=price_and_space(v["plan"],m-1)
            assert all(v[j]==z for j,z in metrics.items())
        a[m]=v
    return a
if __name__=="__main__":compile_all()
