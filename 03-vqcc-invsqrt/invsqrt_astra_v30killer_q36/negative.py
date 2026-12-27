# SPDX-License-Identifier: Apache-2.0
"""Negative and positive checks of the independent sign proof, without changing the candidate."""
import json,numpy as np
from proof import parse,transfer,ROOT,PH
p=ROOT/'output/invsqrt.kmx'
ops,groups,birth,uses=parse(p)
x=np.unique(np.r_[np.arange(1,257),np.linspace(257,3133452,3968,dtype=np.int64)])
price,*_=transfer(ops,groups,birth,uses,x)
report={'inputs':len(x),'control':str(price)}
for i,(g,r,k,t) in enumerate(ops):
    if g=='CZ' and k is not None and not any(a<=i<b for a,b,_ in groups):
        bad=ops[:]
        bad[i]=('NEG',[],k,None)
        try:transfer(bad,groups,birth,uses,x)
        except AssertionError as ex:
            if 'nonzero symbolic sign' in str(ex):
                report['wrong_phase_rejected']={'operation':i,'reason':str(ex)}
                break
assert 'wrong_phase_rejected' in report
bad=ops+[('X',[35],None,None)]
try:transfer(bad,groups,birth,uses,x)
except AssertionError:report['dirty_scratch_rejected']=True
assert report['dirty_scratch_rejected']
print(report)
(p.parent/'proof_controls.json').write_text(json.dumps(report,indent=2))

