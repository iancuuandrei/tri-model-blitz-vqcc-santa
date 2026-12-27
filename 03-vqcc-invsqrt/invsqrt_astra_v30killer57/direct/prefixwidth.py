# SPDX-License-Identifier: Apache-2.0
"""Enumerate folded MAIN prefix widths and test frame recoverability.
Each top carry is evaluated from the true signed accumulator on all legal x.
"""
from oracle import words
from prefix import compact,anf
import numpy as np
import json
def states():
    # Prefix decisions through row 11 depend only on u>>11,
    # since every subtractand there is a multiple of 2^11.
    s=set()
    for i in range(0,3133452,65536):
        x=np.arange(i+1,min(i+65536,3133452)+1,dtype=np.int64)
        _,q,p,u,y,r=words(x,'root')
        s.update(map(int,np.unique(((u>>11)<<7)|(q&127))))
    a=np.array(sorted(s),np.int64)
    v=a&127;d=257+2*v
    V=(1<<27)+((a>>7)<<11)
    signs={};acc={}
    for t in range(18,10,-1):
        signs[t]=(V<0).astype(np.int64)
        acc[t]=V.copy()
        V-=(1-2*signs[t])*(d<<t)
    return v,acc,signs
def run():
    v,acc,signs=states()
    B=[v>>i&1 for i in reversed(range(7))]
    answers=[]
    for width in range(22,27):
        rows=[]
        stop=width-11
        for t in range(16,stop-1,-1):
            high=(acc[t]>>(width-1))&1
            prev=signs[t+1]
            for terminal in ([True] if t==stop else [False]):
                value=prev if terminal else prev^signs[t]
                info=dict(t=t,terminal=terminal)
                for n in range(8):
                    signals=B[:n]+[high]
                    key=compact(signals,value)
                    if key is not None:
                        p=anf(signals,value,6)
                        info.update(divisor_bits=n,key_count=key[2].bit_count(),
                                    degree=max(map(len,p),default=0) if p is not None else '>6')
                        break
                else:info.update(impossible=True)
                rows.append(info)
        answers.append(dict(width=width,free_at_entry=36-width-7-3,frames=rows))
    print(json.dumps(dict(domain=3133452,keys=len(v),widths=answers),indent=2))
if __name__=='__main__':run()

