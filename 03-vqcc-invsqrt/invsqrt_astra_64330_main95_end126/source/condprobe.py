# SPDX-License-Identifier: Apache-2.0
"""Test each branch-local product against every live affine form."""
from core import *
from affine_erase import sample,packed
from prefix import solve
from collections import defaultdict, Counter
def probe():
    from build import make
    from oracle import config
    c,d=make(config('root'))
    x=sample()
    one=packed(np.ones(len(x)))
    w=[packed((x>>i)&1) for i in range(36)]
    seen=0;hits=[]
    # Only single repairs whose product chain is live at that point.
    for i,o in enumerate(c.ops):
        op=o[0]
        if op=='X':w[o[1]]^=one
        elif op=='CX':w[o[2]]^=w[o[1]]
        elif op in ['CCX','ANDC','CANDC']:
            a,b,z=o[1:4]
            t=w[a]&w[b]
            if op=='CANDC':
                seen+=1
                basis=w[:];basis[z]=0
                t0=solve(basis+[one],t)
                if t0 is not None:hits.append((i,o,t0))
            w[z]^=t
        elif op in ['ANDE','CANDE']:w[o[3]]=0
        elif op=='HMR':w[o[1]]=0
        elif op=='CSWAP':
            m,a,b=o[1:];delta=w[m]&(w[a]^w[b]);w[a]^=delta;w[b]^=delta
        elif op=='SWAP':a,b=o[1:];w[a],w[b]=w[b],w[a]
    assert w==[packed((x>>i)&1) for i in range(36)]
    print(seen,len(hits),hits[:32],flush=True)
if __name__=='__main__':probe()
