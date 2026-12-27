# SPDX-License-Identifier: Apache-2.0
"""Fold initial quotient signs into the divisor plus at most one surviving bit."""
from lower import *
from model import *

def bins(m):
    q=np.arange(1<<m,1<<(m+1))
    d=2*q+1
    hi=(1<<26)/(2*q)
    lo=(1<<26)/(2*q+2)
    # U = 2^27 * (center / sqrt(n) - 1). 16 units include the arithmetic error.
    L=np.maximum(-(1<<(26-m)),np.floor(-lo*2-16)).astype(np.int64)
    H=np.minimum((1<<(26-m))-1,np.ceil(hi*2+16)).astype(np.int64)
    return d,L,H

def possible(m,F=24):
    d,L,H=bins(m)
    base=1<<27
    shift=26-(F-2)
    for j in range(3,30-F):
        t=26-m-j
        for side in ['before','after']:
            data={}
            for q,(D,l,h) in enumerate(zip(d,L,H)):
                scale=int(D)<<int(t)
                opts=set()
                for z in range(int(l+base)//(2*scale),int(h+base)//(2*scale)+1):
                    a=max(l+base,z*2*scale)
                    b=min(h+base,(z+1)*2*scale-1)
                    if a>b:continue
                    y=int(not(z&1))
                    # before row j, previous coefficient times d*2^t is 4*floor(z/2)+2
                    p=(4*(z//2)+2)+(0 if side=='before' else (1-2*y))
                    a-=p*scale;b-=p*scale
                    opts.add((y,a,b))
                data[q]=opts
            ok=[]
            for bit in reversed(range(18,F)):
                def states(z):return {k&1 for k in range(z[1]>>bit,(z[2]>>bit)+1)}
                if all(len(items)==1 or len(items)==2 and not set.intersection(*(states(x) for x in items)) for items in data.values()):ok.append(bit)
            print(m,F,j,side,ok[:6],[(q,sorted(i)) for q,i in data.items() if len(i)>1][:6])
if __name__=='__main__':
    possible(6,23);possible(6);possible(5)
