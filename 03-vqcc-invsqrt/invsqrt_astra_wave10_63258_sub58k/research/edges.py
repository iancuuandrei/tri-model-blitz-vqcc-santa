# SPDX-License-Identifier: Apache-2.0
"""Record exact fixed-point witnesses at scale boundaries and the limiting inputs."""
from pathlib import Path
import sys,json
import numpy as np
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'src'))
from oracle import config,words
from numeric import reference
from router import observable
cases=set(range(1,16))|{183,698,3133452}
for j in range(2,11):cases.update([4**j-1,4**j,4**j+1])
x=np.array(sorted(cases),dtype=np.int64)
k,q,p,u,y,r=words(x,'root')
w=observable(y,k)
target,tol=reference(x)
d=config('root')['delta']
record=[]
for i,xval in enumerate(x):
    obs=int(w[i])
    value=((obs<<28)+sum(int(e) for j,e in enumerate(d) if obs>>j&1))%(1<<64)
    err=((value-int(target[i])+(1<<63))%(1<<64))-(1<<63)
    slack=int(tol[i])-abs(err)
    assert slack>=71998893
    record.append(dict(x=int(xval),scale=int(k[i]),root=int(q[i]),encoded=int(p[i]),
                       numerator=int(u[i]),quotient=int(y[i]),phase_mask=obs,units=value,
                       target=int(target[i]),tolerance=int(tol[i]),signed_error=err,margin=slack))
assert [z['scale'] for z in record[:3]]==[10,10,10]
assert min(record,key=lambda z:z['margin'])['x']==698
assert max(record,key=lambda z:abs(z['signed_error'])/z['tolerance'])['x']==183
(root/'logs/edges.json').write_text(json.dumps(record,indent=2)+'\n')
print(record[:3])
print([r for r in record if r['x'] in (183,698,3133452)])
