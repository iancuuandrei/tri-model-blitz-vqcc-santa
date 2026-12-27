# SPDX-License-Identifier: Apache-2.0
"""Search degree-four two-wire XOR-AND schedules by linear projections."""
import numpy as np
from itertools import combinations
from prefix import solve,compact,states
def signs():
    v,wr,s=states()
    B=[v>>i&1 for i in range(7)]
    w=[1-s[j] for j in range(11,17)]
    return dict(w23=(B[2:][::-1]+[w[2]],w[3]),q19=([B[3]]+w[1:],B[4]))
def reduce_basis(cols):
    e={}
    for i,a in enumerate(cols):
        t=1<<i
        while a:
            b=a.bit_length()-1
            if b not in e:e[b]=(a,t);break
            r,s=e[b];a^=r;t^=s
    def red(a):
        t=0
        for b in sorted(e,reverse=True):
            if a>>b&1:
                r,s=e[b];a^=r;t^=s
        return a,t
    return red
def forms(v):
    x=[0]
    for b in v:x=x+[i^b for i in x]
    return x
def find(sig):
    v,z,o=compact(*sig)
    x=forms(v)
    n=len(x)
    lin=[o]+v
    red=reduce_basis(lin)
    uq={}
    for i in range(1,n):
        for j in range(1,i):
            q,m=red(x[i]&x[j])
            if q:uq[q]=(i,j,m)
    print('products',len(uq),flush=True)
    # h = u0 u1 + u2 u3 + m0*(u0+u2), out = h*(u4+1) or h*u4, plus linear.
    # Solve h's restricted quadratic for each final affine multiplier.
    for mask,k in enumerate(x[1:]+[o^w for w in x[1:]],1):
        m=[a&(o^k) for a in lin]
        if solve(m,z&(o^k)) is None:continue
        L=reduce_basis(lin+[u&k for u in lin])
        goal=L(z)[0]
        for q,(i,j,rm) in uq.items():
            b=x+[w^q for w in x]
            pp={}
            for a in range(1,2*n):
                for d in range(1,min(n,a)):
                    y=L(b[a]&b[d]&k)[0]
                    if (y^goal) in pp:
                        aa,dd=pp[y^goal]
                        s=solve(lin+[u&k for u in lin],z^((b[a]&b[d])^(b[aa]&b[dd]))&k)
                        assert s is not None
                        return dict(first=[i,j,rm],mid=[[a,d],[aa,dd]],end=mask,lin=s)
                    pp[y]=(a,d)
    return None
if __name__=='__main__':
    for key,sig in signs().items():print(key,find(sig),flush=True)
