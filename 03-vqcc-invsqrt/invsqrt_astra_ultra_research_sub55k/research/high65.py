# SPDX-License-Identifier: Apache-2.0
"""Cofactor diagnostics on Y20 = v0 AND Y19 XOR f(v0 XOR Y19,v1..v6)."""
from common import *
from collections import Counter
import struct
def f7():
    v={}
    for i,j in json.loads((BASE/'receipts/sign_slices.json').read_text())['care']:
        x=(i&127)^(i>>7);y=(j&1)^((i&1)&(i>>7))
        assert x not in v or v[x]==y
        v[x]=y
    assert len(v)==128
    return v
def cofs(L,b):
    # Replace the high pivot by the value forced by the parity.
    V=f7();p=L.bit_length()-1
    x=[i&((1<<p)-1)|(i>>p)<<(p+1) for i in range(64)]
    points=[v|((b^((v&L).bit_count()&1))<<p)for v in x]
    return [V[k] for k in points]
def word(a):return sum(int(k)<<j for j,k in enumerate(a))
def degree(x):
    a=x[:]
    for j in range((len(x)-1).bit_length()):
        for i in range(len(x)):
            if (i>>j)&1:a[i]^=a[i^(1<<j)]
    return max([i.bit_count()for i,c in enumerate(a)if c]+[-1])
def scan():
    top=[];freq=Counter()
    for L in range(1,128):
        for b in range(2):
            u=cofs(L,b);d=degree(u);freq[d]+=1
            if d<=4:top.append((L,b,d,word(u)))
    print('degrees',freq,top)
    out=open(BASE/'scratch/high4.bin','xb')
    for L,b,d,h in top:
        for i in (0,1):out.write(struct.pack('<QQ',2**64-1,word(cofs(L,b^i))))
    out.close()
    write('high4',dict(word=hex(word(list(map(f7().__getitem__,range(128))))),degrees=freq,cases=top))
if __name__=='__main__':scan()
