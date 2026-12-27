# SPDX-License-Identifier: Apache-2.0
"""Test reversible permutations of two low dividend bits, including x=1..15."""
from pathlib import Path
import itertools,sys,json
R=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(R/'src'))
from lp_negative import Chart
import numpy as np
from folded import correction
from numeric import M,main
from router import observable
from angles import WITNESS
t=Chart('root');t.prepare(correction(),(0,1,3,2),4)
for i in range(0,1048576,65536):
    ix=slice(i,i+65536)
    t.w[ix]=observable(t.w[ix]>>t.k[ix],t.k[ix])
t.error=((t.w.astype(np.uint64)<<28)-t.tar).view(np.int64)
x=np.arange(1,64,dtype=np.int64)
k,n,q,dr=M.norm_root(x)
s,_=M.div1(q,dr)
D=M.div2_dividend(s,k*0)
report=[]
for code in itertools.permutations([1,2,3]):
    bits=np.array(code)[k-8]
    z,_=M.div2(q,D^bits)
    _,P=M.quotient(z)
    u=2*P+correction()[(P>>7)+2048];y,r=main(q,u)
    assert np.all((u>=-524288)&(u<524288)&(y>=2**25)&(y<2**26))
    t.w[:63]=observable(y,k)
    t.error[:63]=((t.w[:63].astype(np.uint64)<<28)-t.tar[:63]).view(np.int64)
    rec,ix=t.lp(mask=0,seed=np.array(WITNESS)-1,stop=False)
    report.append(dict(codes=code,n=t.n,margin=rec.get('margin'),bound=rec['bound'],
                       selected_rows=len(ix),worst_input=rec.get('worst_x'),steps=rec['steps'],
                       rejected=rec['rejected']))
    print(report[-1],flush=True)
(R/'logs/park.json').write_text(json.dumps(report,indent=2)+'\n')
