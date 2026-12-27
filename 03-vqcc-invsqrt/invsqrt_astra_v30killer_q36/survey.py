# SPDX-License-Identifier: Apache-2.0
"""Search low digit approximations and four-way phase routing, in exact units."""
from screen import Chart,brief
from hsearch import spec
from pathlib import Path
import numpy as np,json
ROOT=Path(__file__).resolve().parent

def pieces(H=5):
    t=np.arange(-2048,2048)
    z=[None,(t<0).astype(int)]+[1-(t>>(12-i)&1) for i in range(2,13)]
    p=lambda i,j:1^(z[i]^z[j])
    sq=sum(p(i,j)<<(12-i-j) for i in range(1,7) for j in range(i+1,13) if i+j<=12)
    l=[p(i,13-i) for i in range(1,7)]
    f=[p(i,14-i) for i in range(2,7)]
    mid=((t>>(12-H))<<(19-H))+(1<<(18-H))
    cb=(mid**3+(1<<50))>>51
    return t,z,p,sq,l,f,cb

def exact(H=5,off=-2,S=14):
    t,z,p,w,l,f,cb=pieces(H)
    # 4096 - 4*1359 - 2*6 - 5 + 1 = -1356
    v=2*(w-339+((2*(sum(l)+cb+off)+(sum(f) if S==14 else 5))>>2))
    return v+(t&1)

def route(y,k):
    # For output column j the in-group rotation is by k mod 4.
    # A missing lower word can be supplied by that column's first-stage wire.
    w=y<<k
    for j in range(10):
        w|=(((y>>((j&~3)+((j-k)&3)))&1)&(k>j)).astype(np.int64)<<j
    return w

def evaluate(chart,h,code=(0,1,3,2),drop=0,mode=4,early=True):
    chart.prepare(h,code,mode)
    if chart.wrap:return {'rejected':True,'wrap':chart.wrap}
    if mode==4:
        k=chart.k
        end=1<<20
        from router import observable
        chart.w[:end]=observable(chart.w[:end]>>k[:end],k[:end])
        chart.error=((chart.w.astype(np.uint64)<<28)-chart.tar).view(np.int64)
    r=chart.fit(drop)
    return r

def run():
    chart=Chart('root')
    for S,H,off in [(13,4,-5),(14,5,-2),(14,4,-2),(13,5,-4),(13,4,-4)]:
        h=exact(H,off,S)
        if S==13:assert np.array_equal(h,spec(8,13,H,off,0))
        for mode in [4,2]:
            for drop in (0,1):
                r=evaluate(chart,h,drop=drop,mode=mode)
                print((S,H,off,mode,drop),brief(r),flush=True)
                if not r['rejected']:
                    (ROOT/'tmp'/f'new{S}_{H}_{off}_{mode}_{drop}.json').write_text(json.dumps(r,indent=2))
if __name__=='__main__':run()
