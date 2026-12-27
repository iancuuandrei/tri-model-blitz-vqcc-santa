# SPDX-License-Identifier: Apache-2.0
"""Fixed-basis counterfactuals for the local arithmetic. No external circuit inputs."""
import json,sys,hashlib
import numpy as np
from pathlib import Path
base=Path(__file__).parent.resolve()
sys.path.insert(0,str(base/'verified'))
from oracle import config,words
from numeric import reference
from router import observable
from angles import WITNESS
coef=config('root')
def slack(w,t,tol):
    err=((w.astype(np.uint64)<<28)-t).view(np.int64)
    err+=((w[:,None]>>np.arange(33))&1)@np.array(coef['delta'],dtype=np.int64)
    return tol-np.abs(err)
target=3133452
out={}
for i in range(1,1+target,65536):
    x=np.arange(i,min(i+65536,1+target))
    k,q,p,u,y,r=words(x,'root')
    t,tol=reference(x)
    w=observable(y,k)
    for name,value in [('compiled',w),('zero_low_copies',y<<k),('force_k10_to_k8',observable(y,np.minimum(k,np.where(k==10,8,10))))]:
        doc=out.setdefault(name,dict(violations=0,margin=1<<62,minimum_x=None,first_bad=[],affected_words=0))
        v=slack(value,t,tol)
        doc['affected_words']+=int(np.sum(value!=w))
        doc['violations']+=int(np.sum(v<=0))
        tmin=int(np.argmin(v))
        if v[tmin]<doc['margin']:doc.update(margin=int(v[tmin]),minimum_x=int(x[tmin]))
        if len(doc['first_bad'])<15:
            doc['first_bad'].extend([int(j) for j in x[v<=0][:15-len(doc['first_bad'])]])
assert out['compiled']['violations']==0 and out['compiled']['margin']==coef['margin']
assert out['force_k10_to_k8']['first_bad']==[1,2,3]
check=dict(reference='local folded arithmetic with its own angles held fixed',domain=target,
           kmb_sha256=hashlib.sha256((base/'verified/output/invsqrt.kmb').read_bytes()).hexdigest(),
           angles_continuous_margin=coef['bound'],witness_count=len(WITNESS),studies=out)
(base/'sensitivity.json').write_text(json.dumps(check,indent=2)+'\n')
print(check)
