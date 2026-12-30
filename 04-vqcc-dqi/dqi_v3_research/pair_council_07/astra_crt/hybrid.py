# SPDX-License-Identifier: Apache-2.0
"""62 scalar discrepancies and four projective residues -> weighted pair, and back.
No simultaneous polynomial basis rows are used for either conversion.
"""
from anchors import *
def xtau(y,b,k):
    if y is INF:return INF
    x=(0,1) if k>=0 else pinv((0,1),b)
    for _ in range(abs(k)):y=pp(y,x,b)
    return y
def plus(y,x):
    return INF if y is INF else (y[0]^x,y[1])
def project(y,b,swap,lam,reverse=False):
    if reverse:
        out=plus(xtau(y,b,-1),lam)
        return pinv(out,b) if swap else out
    return xtau(plus(pinv(y,b) if swap else y,lam),b,1)
def qtail(z,a,p):
    # Four finite pivots on the eight remaining coefficient slots.
    F,G=35-a,a-28
    ds=[G,F]
    work=[xtau(y,b,G-F) for y,b in zip(z,CLOSE)]
    if F>G:work=[pinv(y,b) for y,b in zip(work,CLOSE)]
    terms=[]
    for i,b in enumerate(CLOSE):
        l=int(ds[1]>ds[0])
        h=work[i]
        j=l if h is not INF else 1-l
        terms.append((j,h,abs(ds[0]-ds[1])==1))
        ds[j]-=2
        swap=l!=int(ds[1]>ds[0])
        for k in range(i+1,4):
            work[k]=act(work[k],h,b^CLOSE[k],CLOSE[k],swap,False)
    assert sum(ds)==-1
    k=ds.index(max(ds))
    out=[[],[]]
    out[k]=[0]*max(ds)+[1]
    lead=[0,0];lead[k]=1
    for b,(j,h,gap1) in reversed(list(zip(CLOSE,terms))):
        out[j]=product(out[j],qs(b))
        if h is not INF:
            out[j]=add(out[j],product(out[1-j],list(h)))
            if gap1:lead[j]^=mul(lead[1-j],h[1])
    assert len(out[1])==F+1 and out[1][-1]==lead[1]!=0
    return [scale(v,div(p,lead[1])) for v in out]
def merge(n,d,delta,sw,lam):
    if sw:return d,add(n,[0]*delta+d,lam)
    if lam:
        assert delta<=0
        n=add(n,[0]*(-delta)+d,lam)
    return n,d

def from_h(h,e):
    p=1;a=0
    z=[xtau(rem(e,b),b,1) for b in CLOSE]
    path=[]
    for t,w in enumerate(h):
        delta=t+1-2*a
        sw=bool(w and delta>0)
        if sw:
            pnext=div(w,p)
            lam=div(p,pnext)
            p=pnext
            a=t+1-a
        else:lam=div(w,mul(p,p))
        z=[project(y,b,sw,lam) for y,b in zip(z,CLOSE)]
        path.append((delta,sw,lam))
    n,d=qtail(z,a,p)
    assert d[-1]==p and len(d)==36-a
    for delta,sw,lam in reversed(path):n,d=merge(n,d,delta,sw,lam)
    assert len(d)==36 and d[35]==1
    return [n,d]
def to_h(nd):
    n,d=nd
    a=0
    h=[];path=[]
    for t in range(62):
        F,G=35-a,34-t+a
        delta=F-G
        p=d[-1]
        assert len(d)==F+1 and (not n or len(n)<=G+1)
        x=n[G] if G>=0 and len(n)==G+1 else 0
        sw=bool(delta>0 and x)
        h.append(mul(p,x))
        if sw:
            lam=div(p,x)
            n,d=add(d,[0]*delta+n,lam),n
            a=t+1-a
        else:
            lam=div(x,p)
            n=add(n,[0]*max(0,-delta)+d,lam)
        path.append((sw,lam))
    F,G=35-a,a-28
    z=[xtau(ratio(rem(n,b),rem(d,b),b),b,F-G) for b in CLOSE]
    for sw,lam in reversed(path):
        z=[project(y,b,sw,lam,True) for y,b in zip(z,CLOSE)]
    e=[]
    for i,b in enumerate(CLOSE):
        r=xtau(z[i],b,-1)
        q=allmods(CLOSE[:i]+CLOSE[i+1:])
        assert r is not INF
        e=add(e,product(q,list(ratio(r,rem(q,b),b))))
    return h,e+[0]*(8-len(e))

def linear_fusion(t,e):
    R=allmods(Q[4:])
    B=[sumxor(mul(R[i+j+1],t[j]) for j in range(62-i)) for i in range(62)]
    return [rem(add(B,product(R,e)),b) for b in Q]

def anchored_test(xg):
    sy=moments(xg)
    t,e=split(sy)
    h,a=packet(t)
    nd=from_h(h,e)
    assert nd==direct(xg,M)
    assert to_h(nd)==(h,e)
    assert linear_fusion(t,e)==linear_in(sy)
    return a

