# SPDX-License-Identifier: Apache-2.0
"""Form exact sets of high arithmetic interface states. Low MU only joins
after this transfer, so a census of (v,U>>cut) is sufficient."""
from cube_base import make
from common import *
from time_span import Lin,pack
from itertools import combinations
@lru_cache(None)
def live(cut=12):
    x=make(6)
    hist=np.zeros(1<<(27-cut),bool)
    for i in chunks(65536):
        f=x[i-1]
        hist[((f['q'].astype(I)&127)<<(20-cut))|((f['U']>>cut)&((1<<(20-cut))-1))]=1
    a=np.flatnonzero(hist)
    v=a>>(20-cut);u=(a&((1<<(20-cut))-1))<<cut
    u-=((u>>19)&1)<<20
    d=257+2*v
    r={};y={};t=(1<<27)+u
    for j in range(18,cut-1,-1):
        r[j]=t;y[j]=(t>=0).astype(I)
        t=t-np.where(t>=0,d<<j,-(d<<j))
    assert y[17].min()==1
    return v,u,r,y
def degree(x,z,n):
    l=Lin(0,True);one=(1<<len(x))-1;bits=[pack(x>>i&1)for i in range(n)]
    for d in range(n+1):
        for I0 in combinations(range(n),d):
            a=one
            for i in I0:a&=bits[i]
            l.add(a,I0)
        if l.answer(pack(z))!=None:return d
    assert False
def spec(b,t,kind='delta',extra=''):
    v,u,r,y=live()
    if kind=='delta':f=y[t+1]^y[t]
    elif kind=='sign':f=y[t]
    elif kind=='close':f=y[t+1]
    elif kind=='carry':f=(r[t]>>(b-1))&1
    else:raise ValueError(kind)
    high=(r[t]>>(b-1))&1;extras=[]
    if extra=='p':extras+=[y[t+1]]
    if extra=='u':extras+=[(u>>19)&1]
    if extra=='r':extras+=[(r[t]>>(b-2))&1]
    if extra=='alt':
        x=(r[t]>>(b-2))&1;high=x^y[t+1]
    for m in range(1,8):
        z=(v>>(7-m))|(high<<m)
        for i,k in enumerate(extras):z|=k<<(m+i+1)
        cols=np.unique((z<<1)|f)
        if len(set(cols>>1))<len(cols):continue
        n=m+1+len(extras);d=degree(cols>>1,cols&1,n)
        return dict(width=b,step=t,kind=kind,extra=extra,m=m,n=n,cells=len(cols),degree=d,
                    mask=sum(1<<int(i>>1)for i in cols),target=sum(int(i&1)<<int(i>>1)for i in cols))
def run():
    data={}
    for b in (24,23,22):
        for t in (16,15,14,13,12):
            trials=[]
            for kind,other in [('delta',''),('sign','p'),('sign',''),('close',''),('delta','r')]:
                s=spec(b,t,kind,other)
                if s:trials.append(s)
            data[f'{b}_{t}']=trials
            print(b,t,' '.join(str((s['kind']+s['extra'],s['n'],s['cells'],s['degree']))for s in trials),flush=True)
    write('wildcells',dict(count=len(live()[0]),slots=data))
    with open(BASE/'scratch/wildgo.txt','w') as f:
        for t in [16,15,14,13]:
            s=data['23_'+str(t)][0]
            print(t,s['n'],s['mask'],s['target'],file=f)
if __name__=='__main__':run()
