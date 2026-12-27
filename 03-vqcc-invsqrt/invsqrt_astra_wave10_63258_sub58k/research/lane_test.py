# SPDX-License-Identifier: Apache-2.0
"""Search a cheaper low-prefix route in the two four-valued scale lanes."""
from pathlib import Path
import sys,json
R=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(R/'src'))
from lp_negative import Chart
import numpy as np
from folded import correction
from router import observable
from oracle import words
from angles import WITNESS
t=Chart('root')
t.prepare(correction(),(0,1,3,2),4)
for i in range(0,1048576,65536):
    ix=slice(i,i+65536)
    t.w[ix]=observable(t.w[ix]>>t.k[ix],t.k[ix])
t.error=((t.w.astype(np.uint64)<<28)-t.tar).view(np.int64)
full=t.w[:15].copy()
x=np.arange(1,16,dtype=np.int64)
ks,q,p,u,ys,r=words(x,'root')
def lane(r,s):
    # All low k use the original truth table. Removing s transpositions
    # changes only p=3 where l and h are both set. The low interpolation
    # extends the p<=2 formula. The first spill moves to d[s].
    out=np.zeros(15,np.int64)
    for i,(y,k) in enumerate(zip(ys,ks)):
        if (k+3-r)//4!=3:continue
        d=[(y>>(4*j+((r-k)&3)))&1 for j in range(6)]+[0]
        u=d[:s]+[d[-1]]+d[s:-1]
        z=[d[0]]+[d[0] if s else u[1]]
        for j in range(2,7):
            z.append((d[j]^d[j-1]^d[j-2]) if j<=s else u[j-2])
        z.extend([u[s]^u[5],u[6]])
        for j in range(1,9):
            b=4*j+r
            out[i]|=(z[j]^((full[i]>>b)&1))<<b
    return out
assert np.all(lane(0,0)==0) and np.all(lane(1,0)==0)
report=[]
for s in range(5):
 for z in range(5):
    qword=full^lane(0,s)^lane(1,z)
    t.w[:15]=qword
    t.error[:15]=((qword.astype(np.uint64)<<28)-t.tar[:15]).view(np.int64)
    rec,ix=t.lp(mask=0,seed=np.array(WITNESS)-1,stop=False)
    report.append(dict(cuts=[s,z],savings=[0,1,2,4,5][s]+[0,1,2,4,5][z],
                       n=t.n,margin=rec.get('margin'),bound=rec['bound'],selected_rows=len(ix),
                       worst_input=rec.get('worst_x'),steps=rec['steps'],rejected=rec['rejected']))
    print(s,z,report[-1],flush=True)
(R/'logs/lane_test.json').write_text(json.dumps(report,indent=2)+'\n')

