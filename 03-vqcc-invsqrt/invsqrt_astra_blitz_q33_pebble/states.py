# SPDX-License-Identifier: Apache-2.0
"""Exact reachable prefix signatures, derived only from the arithmetic."""
from functools import lru_cache
import numpy as np
from h1 import correction
from numeric import frontend, main
from scale import CODE
from core import ROOT
from itertools import combinations

@lru_cache(None)
def sig():
    f=ROOT/'tmp'/'signature.npz'
    if not f.exists():
        f.parent.mkdir(exist_ok=True)
        a=[]
        for i in range(1,3133453,262144):
            x=np.arange(i,min(3133453,i+262144),dtype=np.int64)
            k,q,p=frontend(x)
            p^=np.array(CODE)[np.maximum(0,k-7)]
            u=p*2+correction()[(p>>7)+2048]
            y,_=main(q,u)
            a.append(np.unique((q-128)<<29 | ((u & 1048575)<<9) | ((y>>16)&511)))
        keys=np.unique(np.concatenate(a))
        # All sign predicates down to t=10 and all residue bits >= 19
        # are constant for fixed divisor and high ten dividend bits.
        v=keys>>29
        y=keys&511
        u=((keys>>9)&1048575) - ((keys>>28)&1)*1048576
        mask=v<<19 | ((u>>10)&1023)<<9 | y
        _,ix=np.unique(mask,return_index=True)
        np.savez(f,v=v[ix],u=u[ix],y=y[ix])
    with np.load(f) as a:
        v,u,y=map(lambda s:a[s],('v','u','y'))
    d={f"v{i}":v>>i&1 for i in range(7)}
    d.update({f"b{i+17}":y>>i&1 for i in range(9)})
    V=(1<<27)+u
    for t in range(18,9,-1):
        s=(V<0).astype(np.int64)
        d[f's{t}']=s
        if t<=16: assert (s==1-d[f'b{t+9}']).all()
        for w in range(20,26):
            d[f'r{t}_{w}']=V>>(w-1)&1
        V -= (1-2*s)*((257+2*v)<<t)
    return d

@lru_cache(None)
def end_dict():
    a=sig()
    keep={k:y for k,y in a.items() if k[0] in "vb"}
    _,j=np.unique(sum(v<<i for i,v in enumerate(keep.values())),return_index=True)
    return {k:v[j] for k,v in keep.items()}

def samples(names,goals):
    d=sig() if any(k[0] not in "vb" for k in (*names,*goals)) else end_dict()
    a=sum(d[s]<<i for i,s in enumerate(names))
    z=np.bitwise_xor.reduce([d[s] for s in goals])
    table=np.full(1<<len(names),-1,dtype=np.int8)
    table[a]=z
    if np.any(table[a]!=z): return None
    return tuple(map(int,table))
def check(names,targets):
    for i in range(1,len(names)+1):
        s=samples(names[:i],targets)
        if s is not None: return (i,sum(1 for x in s if x>=0))
    return 'fail'
if __name__=='__main__':
    print('size',len(sig()['v1']))
    v=[f'v{j}' for j in range(6,-1,-1)]
    b=[f'b{j}' for j in range(25,16,-1)]
    for w in range(21,26):
        print('aperture',w)
        for t in range(16,w-12,-1):
            print(t,check([f'r{t}_{w}']+v,[f's{t}']),check([f'r{t}_{w}']+v,[f's{t}']+([f's{t+1}'] if t<16 else [])))
    for i in range(17,26):
        print('recover',i,check([f'b{i-1}']+v if i>17 else v,[f'b{i}']))
    for i in range(7):
        print('recover v',i,check(([f'v{i-1}'] if i else [])+b,[f'v{i}']))
    for j in range(19,24):
        print(j)
        for i in range(7):
            print('swap',i,check([f'b{j}']+[f'v{k}' for k in range(6,-1,-1) if k!=i]+[f'b{k}' for k in range(j-1,16,-1)],[f'b{j+1}',f'v{i}']))
