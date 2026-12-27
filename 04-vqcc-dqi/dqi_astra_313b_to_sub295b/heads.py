# SPDX-License-Identifier: Apache-2.0
"""Independent field recurrence on the simulator's stage values."""
from hoist6 import prod,cap,ev,radical,sqrt,mul,inv
import numpy as np,json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def conj(x):return x^(x>>12)
def recip(x):
    norm=prod(x,conj(x))
    return prod(conj(x), inv(norm)) if x else 0
def at(x,j):
    return x^mul(x>>12,j*2)
def split(x):return (x&4095,x>>12)
def packed(a):return [int(x)|(int(y)<<12) for x,y in a[:66].reshape(-1,2)]
def check(raw,h):
    heads=[recip(raw[0])]
    events=[]
    for a in range(1,17):
        s=a*2-1
        z=4096^(2*a)
        n,d,e=raw[s],1,raw[s+1]
        for j in range(a):
            k=cap(a)^cap(j)
            if j:
                A=heads[2*j-1]
                e^=prod(n,sqrt(A>>12))
                n,d=prod(d^prod(at(A,a),n),inv(k)),n
            B=heads[2*j]
            e^=prod(n,radical(split(B),j,z))
            n,d=prod(d^prod(at(B,a),n),inv(k)),n
            e=prod(e,inv(k))
        if not n:
            events.append((s,'n=0',d,e))
            if s>=17:n,d=d,n
        p=at(prod(d,recip(n)),a)
        x=prod(e,recip(n))^sqrt(p>>12)
        if not x:events.append((s+1,'x=0',p))
        v=recip(x)
        q=at(prod(v,v),a)
        heads+=[p,q]
    return heads,events
if __name__=='__main__':
    data=np.load(ROOT/'receipts/control_trace.npz')
    bad=[];q=[]
    for i,(r,h) in enumerate(zip(data['geometry'],data['extract'])):
        raw=packed(r)
        H=packed(h)
        heads,events=check(raw,H)
        delta=[i for i in range(len(H)) if H[i]!=heads[i]]
        if delta:bad.append(i)
        if i<9:print(i,'delta',delta,'events',events,flush=True)
        if i<6:q.append(dict(observed=H,calculated=heads,delta=delta,events=events))
    print(len(bad),'mismatching lanes')
    (ROOT/'receipts/heads.json').write_text(json.dumps(q,indent=2))
