# SPDX-License-Identifier: Apache-2.0
"""Lift true adjacent quotient sign frames on the admitted MAIN prefix."""
from words import *
from prefix import solve
from itertools import combinations
def mid_points(lo=14):
    w=get()
    mask=(1<<(20-lo))-1
    a=np.zeros(1<<(27-lo),bool)
    for x in chunks(65536):
        y=w[x-1]
        a[(y['q'].astype(I)&127)* (mask+1) + ((y['U'].astype(I)>>lo)&mask)]=True
    keys=np.flatnonzero(a)
    q=keys>>(20-lo);u=(keys&mask)<<lo
    u-=((u>>19)&1)<<20
    return q,u
def bits(a,n,l=0):
    return [(a>>j)&1 for j in range(l,l+n)]
def calc(lo=14):
    v,u=mid_points(lo);d=2*v+257
    acc=(1<<27)+u-3*d*(1<<17)
    m=(1<<24)-1
    r=acc&m
    # head.init's complement frame. The first t=16 switch has an extra X.
    # This is checked against the actual source graph below.
    from verify_logic import run
    from formulae import frame16,frame15,frame14,w23
    pos={}
    for t,prog in [(16,frame16),(15,frame15),(14,frame14),(13,w23)]:
        vh=bits(v,7)[::-1]
        args=vh[:len(prog['inputs'])-1]+[((r>>23)&1)^int(t==13)]
        f=run(prog,dict(zip(prog['inputs'],args)))[0]
        if t==16:f=f^1
        post=r^(f*((1<<23)-(1<<14)))
        new=(post+(d<<t))&m
        pos[t]=(r,post,new,f,acc.copy())
        r=new
        acc-=np.where(acc>=0,d<<t,-(d<<t))
    return v,u,pos
def source(lo=14):
    from core import Tape,K
    from bm import mainstage
    from verify_logic import run
    v,u=mid_points(lo);d=257+2*v;n=len(v)
    c=Tape(36);c.free=[35,34,33,32,31,30];c.live=30;c.peak=30
    U0=list(range(20));Q=list(range(20,27));F=list(range(27,30))
    reg,_=mainstage(c,U0,Q)
    s=K.Sim(n,36);s.set_word(U0,u);s.set_word(Q,v)
    acc=(1<<27)+u-3*d*(1<<17)
    pos={}
    idx=0
    # Capture the emitter at the two sides of sign transvection and adder
    # by comparing with its recorded blocks.
    def word():
        return sum(s.q[q].astype(I)<<j for j,q in enumerate(reg))
    starts=[i for i,o in enumerate(c.ops) if o[0]=='BBEG']
    ends=[i for i,o in enumerate(c.ops) if o[0]=='BEND']
    for t,pre,post in [(16,ends[0]+1+7,starts[1]),(15,ends[1]+1,starts[2]),(14,ends[2]+1,starts[4]),(13,ends[4]+1,ends[5]+2)]:
        s.run(c.ops,idx,pre);a=word();s.run(c.ops,pre,post);b=word();idx=post
        f=((a^b)>>14)&1
        assert np.array_equal(a^b, f*((1<<23)-(1<<14))),(t,np.unique(a^b))
        pos[t]=(a,b,f,acc.copy())
        acc-=np.where(acc>=0,d<<t,-(d<<t))
    return v,u,pos
def pack(v):
    return int.from_bytes(np.packbits(v,bitorder='little'),'little')
def basis(v,regs,f,ids):
    n=len(f);one=(1<<n)-1;F=pack(f)
    xs=[pack((v>>j)&1) for j in range(7)]+[pack(r) for r in regs]
    keys=['v'+str(j) for j in range(7)]+list(ids)
    cols=[];lab=[]
    for deg in range(5):
        for group in combinations(range(len(xs)),deg):
            w=one
            for j in group:w&=xs[j]
            cols.append(w);lab.append(tuple(keys[j] for j in group))
        z=solve(cols,F)
        if z is not None:
            return dict(degree=deg,terms=[k for i,k in enumerate(lab) if z>>i&1])
    return dict(degree=5)
def degrees():
    v,u,pos=source()
    print('sample',len(v))
    out={}
    for t,(r,p,f,acc) in pos.items():
        print('t',t,'frame',int(f.sum()),'pre',np.unique((r^acc)&((1<<24)-(1<<t)))[:4])
        for form in ['raw','erase','after','free23']:
            labels=[]
            if form=='raw':ids=range(22,t-1,-1);q=r
            if form=='erase':ids=range(22,t-1,-1);q=r
            if form=='after' or form=='free23':ids=range(22,t-1,-1);q=p
            vs=[((q>>i)^(q>>max(t,14)))&1 for i in ids if i>max(t,14)]
            labels=[str(i)+'^'+str(max(t,14))for i in ids if i>max(t,14)]
            if form not in ('erase','free23'):vs.append((q>>23)&1);labels.append('23')
            if form in ('after','free23'):vs.append((q>>max(t,14))&1);labels.append(str(max(t,14)))
            h=basis(v,vs,f,labels)
            print(form,h['degree'],len(h.get('terms',[])),h['terms'][:3] if 'terms'in h else '-')
            out[str(t)+form]=h
    write('frame_degrees',dict(cases=len(v),fit=out))
if __name__=='__main__':degrees()
