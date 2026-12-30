# SPDX-License-Identifier: Apache-2.0
"""An independent transposed tensor for the 63-word extension only.
The two kernels and the 35 upper moments are live. Not a Q=876 schedule.
"""
from functools import lru_cache
import random
from joint import SQ,inv,dot,mul,pw,prod

@lru_cache(maxsize=None)
def lag(n):
    rows=[]
    for a in range(n):
        p=[1]
        for j in range(n):
            if a!=j:p=prod(p,[j,1])
        f=inv(dot(p,[pw(a,i) for i in range(n)]))
        rows.append([mul(f,t) for t in p])
    # I = V^{-1} V gives the whole reconstruction tensor.
    for j in range(n):
        v=[pw(a,j) for a in range(n)]
        assert [dot(v,col) for col in zip(*rows)]==[int(i==j) for i in range(n)]
    return rows

def middle(a,b,n,log):
    """Output i = sum_j a[j]*b[i+j]. Count one nonlinear product per point."""
    assert len(b)==len(a)+n-1
    log.append([len(a),n,len(b)])
    out=[0]*n
    for alpha,L in enumerate(lag(len(b))):
        x=dot(a,[pw(alpha,j) for j in range(len(a))])
        y=dot(b,L)
        z=SQ[mul(x,y)]
        for i in range(n):out[i]^=mul(pw(alpha,2*i),z)
    assert out==[SQ[dot(a,b[i:i+len(a)])] for i in range(n)]
    return out

def plan(high,a,b):
    # T_2r+p = (sum_i Kp_i S_(35+r+i))^2
    T=[0]*63
    log=[]
    for p,K in enumerate([a,b]):
        T[p:32:2]=middle(K,high+[0]*15,16,log)
    for h in (1,2,4,8):
        for p,K in enumerate([a,b]):
            y=middle(K[-(2*h-1):],[0]*(h-1)+T[:2*h-1],h,log)
            for i,z in enumerate(y):T[2*(h+i)+p]^=z
    for p,K in enumerate([a,b]):
        T[32+p::2]=middle(K,high[16:]+T[:31-p],16-p,log)
    return T,log

def verify():
    rng=random.Random(826004)
    for rep in range(8):
        hi,a,b=[[rng.randrange(4096) for _ in range(35)] for _ in range(3)]
        data=hi.copy()
        for i in range(63):data.append(SQ[dot(b if i&1 else a,data[i//2:i//2+35])])
        T,log=plan(hi,a,b)
        assert T==data[35:]
    count=sum(d for u,v,d in log)
    assert count==273
    return dict(test_vectors=rep+1,blocks_input_width_output_width_rank=log,isolated_products=count,
                raw_bits=(35*3+63)*12,with_low_input=(35*4+63)*12,projected_product_only_T_each=count*42,
                dense_elimination_trailing_products=64*sum(i*i for i in range(35)),
                dense_elimination_trailing_T_model=42*64*sum(i*i for i in range(35)))

