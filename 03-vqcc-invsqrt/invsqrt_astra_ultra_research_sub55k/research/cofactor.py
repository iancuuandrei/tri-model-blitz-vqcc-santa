# SPDX-License-Identifier: Apache-2.0
"""Candidate factorization of the low carry inversion and signed lift outputs."""
from lift_joint import *
from itertools import combinations
def factor(x,y,n):
    t={int(i):int(j) for i,j in zip(x,y)}
    ans=[]
    for d in range(1,1<<n):
        mask=(1<<d.bit_length())>>1
        z=[v for v in range(1<<n) if not v&mask and v in t and v^d in t]
        r=sum((t[p]^t[p^d])<<j for j,p in enumerate(z))
        cols=[];lab=[]
        for deg in range(4):
            for ss in combinations([i for i in range(n) if 1<<i!=mask],deg):
                m=sum(1<<j for j in ss)
                cols.append(sum(((q&m)==m)<<j for j,q in enumerate(z)));lab.append(m)
            sol=solve(cols,r)
            if sol is not None:
                ans.append((deg,d,len(z),[m for j,m in enumerate(lab) if sol>>j&1]));break
    return sorted(ans)
def run0():
    i,k=cells();c0=(k&1)
    ys=[(k>>1)&1,(-k>>2)&1,(-k>>3)&1]
    obs={}
    for y in range(1,8):
        out=sum(v for j,v in enumerate(ys) if y>>j&1)&1
        r=factor(i,out,7);obs[y]=r[:8]
        print(y,r[:3],flush=True)
    write('carry_deriv',dict(derivatives=obs))
if __name__=='__main__':run0()
