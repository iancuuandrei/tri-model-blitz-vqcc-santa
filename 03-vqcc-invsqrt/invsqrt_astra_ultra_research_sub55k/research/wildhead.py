# SPDX-License-Identifier: Apache-2.0
"""A sequence of overlapping quotient frames. Reprice the live words when
the modulus changes and determine the exact affine decision interfaces."""
from common import *
from head65 import cells
from itertools import combinations
def pieces(cut=12):
    v,u,r,y=cells(cut)
    return v,u,r,y
def columns(t,b,close=False):
    v,u,r,Y=pieces(12)
    z=Y[t+1] if close else (Y[t+1]^Y[t])
    return v,r[t],Y[t+1],z
def create(t,b,close):
    v,a,p,z=columns(t,b,close)
    # First mask coordinate is the MSB, which is not complemented. All
    # lower bits are encoded as a XOR p. Invariant controls have even
    # parity on the lower bits (the frame toggles all but the top).
    k=b-t
    r=((a>>t)&((1<<k)-1))^(p*((1<<(k-1))-1))
    return v,r,z
def projected(v,r,z,k,m,rank1=True):
    # Coarsest v slice that makes the output a function of m bits and
    # invariant parity on the register. Use a GF(2) system on differences.
    ids=(v>>(7-m))
    piv={}
    def add(mask,bit):
        while mask:
            i=mask.bit_length()-1
            if i not in piv:
                piv[i]=(mask,bit);return True
            mask^=piv[i][0];bit^=piv[i][1]
        return not bit
    if not add((1<<(k-1))-1,0):return []
    for j in np.unique(ids):
        a,b=[np.unique(r[(ids==j)&(z==q)])for q in range(2)]
        if len(a)==0 or len(b)==0:continue
        if not add(int(a[0]^b[0]),1):return []
        for g in (a,b):
            for x in g[1:]:
                if not add(int(g[0]^x),0):return []
    return [w for w in range(1<<k)if all(((s&w).bit_count()&1)==v for s,v in piv.values())]
def truth(v,r,z,b,t,m,w):
    n=len(z)
    p=np.asarray([bin(i&w).count('1')&1 for i in range(1<<(b-t))],I)[r]
    idx=(v>>(7-m))|(p<<m)
    state=np.unique(idx*2+z)
    assert len(np.unique(state>>1))==len(state)
    known=sum(1<<int(i>>1)for i in state)
    goals=sum(int(i&1)<<int(i>>1)for i in state)
    return [known,goals]
def inspect():
    ans={}
    for b in (24,23,22,21):
        for t in (16,15,14,13,12):
            for close in (0,1):
                if t==16 and close:continue
                v,r,z=create(t,b,close)
                k=b-t;word=None;ts=[]
                for m in range(1,8):
                    cls=projected(v,r,z,k,m)
                    if cls:
                        word=m;ts=[[w,*truth(v,r,z,b,t,m,w)]for w in cls]
                        break
                print(b,t,'end'if close else 'go',word,len(ts),[z[0]for z in ts[:5]],flush=True)
                ans[f'{b}_{t}_{close}']=[word,ts]
    write('wildhead',dict(data=ans))
if __name__=='__main__':inspect()
