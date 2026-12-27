# SPDX-License-Identifier: Apache-2.0
"""Design a sparse sum of digit-pair XORs with signed leading-digit offsets."""
import numpy as np
from model import ROOT
def square(t,half):
    y=t*0+6144
    sig=(t&4095)^2047
    for i in range(1,7):
        for j in range(i+1,13):
            v=((sig>>(12-i))^(sig>>(12-j)))&1
            for b in (14,13):
                if i+j<=b-1+half:y-=v<<(b-i-j)
    return y
def bounds(f,g):
    r=np.fromfile(ROOT.parent/f'work/interval{f}.bin',np.int32).reshape(4,-1)
    t=np.arange(-2048,2048)
    l,h=r[2*g:2*g+2]
    return (l+((l^t)&1)-(t&1))*2,(h-((h^t)&1)-(t&1))*2+3
def loss(offset,lo,hi):return np.maximum(0,np.maximum(lo-offset,offset-hi))
def analyze(f,mode,half,cb):
    t=np.arange(-2048,2048)
    lo,hi=bounds(f,mode); sq=square(t,half);lo-=sq;hi-=sq
    L=lo.reshape(1<<cb,-1).max(1);H=hi.reshape(1<<cb,-1).min(1)
    mix=(np.arange(-(1<<(cb-1)),1<<(cb-1))+.5)/(1<<(6+cb))
    target=(1<<28)*(5/16*mix**3+35/128*mix**4)
    center=round(np.median((L+H)/2-target))
    q=np.clip(np.rint(target+center).astype(int),L,H)
    val=np.repeat(q,4096>>cb)
    print(f,mode,half,cb,'badbins',sum(L>H),'miss',np.count_nonzero(loss(val,lo,hi)),'max',max(L-H),'center',center,flush=True)
    if f==5 and cb==5:print('low',L.tolist(),'high',H.tolist(),flush=True)
if __name__=='__main__':
    for f in (5,4):
        for g in (0,1):
            for h in (0,1):
                for b in (4,5,6):analyze(f,g,h,b)

