# SPDX-License-Identifier: Apache-2.0
"""Check every signal and every local HMR correction as a truth table on 64 inputs.
No Kickmix import. Complements the integrated circuit and simulator tests."""
from narrow19 import *
import json,operator,functools
from pathlib import Path
x,w,a,b,pairs,nr,init,signals=geometry()
assert len(set(tuple((w>>i)&1 for w in init) for i in range(64)))==64
log=[]
n=6+3
sequence=trial((0,1,2,3))
current=init
for order,step in enumerate(sequence):
    if step[0]=='append':
        _,l,r,pos=step
        assert pos==len(current)<12
        val=lin(current,l)&lin(current,r)
        current=current+[val]
        n+=1
    elif step[0]=='replace':
        _,mat,mask=step
        assert len(mat)==len(rref(mat))==len(current) and not(mask&3)
        current=[lin(current,h) for h in mat]
        val=current[0]&current[1]
        current=[h^(val if mask>>i&1 else 0)for i,h in enumerate(current)]
        n+=1
    else:
        _,mat,debts=step
        assert len(mat)==len(rref(mat))==len(current)
        current=[lin(current,h)for h in mat]
        if order==0:
            # At the first erasure, two original inputs are sent directly
            # to parent masks, before inversion of the three norm bits.
            assert current[-2:]==x[:2] and current[4:7]==w
            assert mat[4:7]==[64,128,256] and not any(h&448 for h in mat[:4]+mat[7:])
            current=current[:-2]
        else:
            for d in reversed(debts):
                v=current.pop()
                h=current+[a&c for a,c in combinations(current,2)]+x
                assert d.bit_length()<=len(h) and v==lin(h,d)
    assert len(current)==len(rref(current))<=12
    log.append([step[0],len(current),n])
assert n==14 and len(current)==10
p=[lin(x[3:],i)&lin(w,i) for i in range(2,8)]
assert current==a+x[3:]+w+p[:1]
hi=[lin(p,r)for r in (42,45,54)]
assert hi==b
n+=len(p)-1
lo=[u^v for u,v in zip(a,b)]
assert n==19
for i in range(64):
    left,right=i&7,i>>3
    L,R=[sum(((value>>i)&1)<<z for z,value in enumerate(words))for words in (lo,hi)]
    assert (mul(left,L)^mul(5,mul(right,R)),mul(left,R)^mul(right,L)^mul(right,R))==(int(i!=0),0)
    assert (mul(L,L)^mul(L,R)^mul(5,mul(R,R)))==sum(((v>>i)&1)<<k for k,v in enumerate(w))
print(json.dumps(dict(width=12,input_count=64,Toffoli=n,states=log,steps=sequence,pointwise_phase_identities=True),indent=2))
