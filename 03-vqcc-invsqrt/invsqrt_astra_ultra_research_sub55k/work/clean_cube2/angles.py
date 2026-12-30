# SPDX-License-Identifier: Apache-2.0
# Modified for the December 2026 VQCC inverse square root research release.
"""Solve the angle minimax basis exactly. No serialized angles or floating LP in the build."""
from fractions import Fraction
from functools import lru_cache
import math
import numpy as np
from numeric import frontend, main, reference
from folded import correction
from router import observable

# Coordinates of the exact minimax face for the streamed digit.
# No rotation coefficients are serialized. BOUNDARY pins active zero
# dual-weight rows to choose a vertex of the optimal face.
WITNESS=(183, 732, 3171, 10699, 30289, 131461, 469188, 1154510, 1352099, 1541035, 2005765, 2103376, 2174075, 2412129, 2435821, 2557444, 2741685, 2938037, 3052216, 158438, 232178, 658191, 1098378, 1283938, 1552964, 1576731, 1590684, 1842342, 1931326, 2135770, 2844242, 2941715, 2959200, 3052604)
BOUNDARY=[(0, 1), (1, 1), (2, 1), (3, 1), (4, 1)]

def solve(A,b):
    # Fraction-free Bareiss elimination, then rational back substitution.
    n=len(b)
    rows=[list(map(int,r))+[int(z)] for r,z in zip(A,b)]
    prev=1
    for j in range(n):
        pos=next(i for i in range(j,n) if rows[i][j])
        rows[pos],rows[j]=rows[j],rows[pos]
        h=rows[j];d=h[j]
        for i in range(j+1,n):
            r=rows[i]
            z=r[j]
            for k in range(j+1,n+1):
                r[k],err=divmod(r[k]*d-h[k]*z,prev)
                assert not err
            r[j]=0
        prev=d
    x=[0]*n
    for j in reversed(range(n)):
        x[j]=Fraction(rows[j][-1]-sum(rows[j][k]*x[k] for k in range(j+1,n)),rows[j][j])
    return x

def features(x):
    from exception import adjust_pre_div2,offset
    k,q,p,_,_=adjust_pre_div2(x)
    from idle import adjusted
    y,_=adjusted(q,2*p+correction()[(p>>7)+2048],k)
    w=observable(y,k)
    target,tol=reference(x)
    err=((w.astype(np.uint64)<<28)+(offset(x).astype(np.uint64)<<61)-target).view(np.int64)
    A=(w[:,None]>>np.arange(33))&1
    return A,err,tol

@lru_cache(None)
def fit():
    A,e,tol=features(np.array(WITNESS,dtype=np.int64))
    weights=solve(A[:-1].T,-A[-1])+[Fraction(1)]
    # Tight constraints choose a vertex inside the optimal face.
    # Their dual multipliers vanish, so retain which side was active.
    assert [i for i,v in enumerate(weights) if not v]==[j for j,_ in BOUNDARY]
    sgn=lambda x:int(x>0)-int(x<0)
    dot=sum(x*int(y) for x,y in zip(weights,e))
    s=np.array([sgn(x)*sgn(dot) for x in weights],np.int64)
    for j,b in BOUNDARY:s[j]=b
    bound=(sum(abs(x)*int(v) for x,v in zip(weights,tol))-abs(dot))/sum(map(abs,weights))
    sol=solve(np.column_stack([A,s]),s*tol-e)
    assert sol[-1]==bound
    d=[round(x) for x in sol[:-1]]
    slack=tol-np.abs(e+A@np.array(d,dtype=np.int64))
    m=int(slack.min())
    assert m>0 and 0<=bound-m<10
    return dict(rejected=False,charge=33/4*(.56*math.log2(2**64*33/(math.pi*m))+5.3),
                rotations=33,margin=m,bound=str(bound),
                angles=[(1<<(28+j))+a for j,a in enumerate(d)],delta=d,
                bias=0,mode=4,mask=[False]*33,complement=False,add_t=False,
                codes=[0,1,2],tag='root',wrap=0,worst_x=WITNESS[int(slack.argmin())])
if __name__=='__main__':
    import json
    print(json.dumps(fit(),indent=2))
