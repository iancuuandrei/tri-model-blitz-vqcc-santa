# SPDX-License-Identifier: Apache-2.0
"""Timing of prefix budgets on the local development pilot only."""
from proof96 import *
checkenv()
q=np.load(D/'pilot/A1/projected.npz')['angle_words']
for k in (1,0):
    x,y=col.ends(q,k)
    t0=time.monotonic()
    for front in ([77,96,6,18],[177,96,4,18],[77,128,8,16]):
        try:p=planes(q,k,front);break
        except (ValueError,AssertionError):continue
    print(k,'planes',front,time.monotonic()-t0,flush=True)
    for n,start in [(10,73),(11,72),(12,71),(12,70),(11,71)]:
        t=time.monotonic()
        opts=front+[94,n,2 if k else 8,start,2500000,36 if k else 27,24 if k else 17]
        try:
            op,st=leaderemit(q,k,p,opts)
            count=attest(op,x,y)
            print(k,n,start,count,st.get('hi'),st.get('W'),st.get('stalls'),time.monotonic()-t,flush=True)
        except (AssertionError,ValueError,StopIteration) as exc:print(k,n,start,'fail',str(exc)[:75],time.monotonic()-t,flush=True)

