# SPDX-License-Identifier: Apache-2.0
"""Exact words from the published M8 gauge. Never reinterpret it as a 16-row gauge."""
from measure import strict
from frontier import modes
from fusion80 import *
from trace80 import record
def run():
    z,m,q,e,w,o,y=strict()
    assert [sum((v>>(2*i)&1)^(v>>(2*i+1)&1) for i in range(92)) for v in m['gauge']]==[48,50,44,38,43]
    rows=[]
    for k in range(4,15):
        prev=y[:,5*k-5:5*k];post=y[:,5*k:5*k+5]
        ops,s=compile80(prev,post,use_gauge=False,beam=8,seed=80+100*k)
        assert modes(prev,post)==(s['m'],s['L'])==(24,15)
        assert s['m']==m['post_sign_m16'][k]
        r=record('strict47_'+str(k),ops,prev,post,dict(s,k=k))
        print(r,flush=True);rows.append(r);save('results/strict47.json',rows)
    check()
if __name__=='__main__':run()
