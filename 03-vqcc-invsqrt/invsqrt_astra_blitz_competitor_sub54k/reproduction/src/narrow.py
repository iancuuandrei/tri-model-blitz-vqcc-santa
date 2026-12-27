# SPDX-License-Identifier: Apache-2.0
"""Width-35 fallback. Release an additional divisor digit at the endpoint."""
from net import *
from prefix import anf
def recover_v2(c,v,r):
    a=np.arange(128,dtype=np.int64)
    d=2*a+257
    bound=((1<<27)//(d-1))+20
    # Outward rounding to each full interval of the frozen prefix.
    for digit in (10,9,8):
        scale=1<<digit
        group=np.arange(-524288,524288,scale)
        x,z=np.nonzero(np.abs(group[None,:])<=bound[:,None]+scale)
        w=(1<<27)+group[z]
        sign=[]
        for t in range(18,digit-1,-1):
            s=(w<0).astype(np.int64)
            if t<=16:sign.append(s)
            w-=(1-2*s)*((257+2*x)<<t)
        terms=anf(sign+[x&1,(x>>1)&1],(x>>2)&1,dmax=10)
        if terms is not None:
            wires=[r[10+j] for j in range(16,digit-1,-1)]+v[:2]
            dirty_poly(c,wires,v[2],terms,r[:10])
            return
    raise ArithmeticError('top quotient does not determine divisor')

