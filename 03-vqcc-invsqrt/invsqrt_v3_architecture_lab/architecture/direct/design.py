"""One nonlinear digit recurrence, followed by two ordinary divisions.
The nonlinear threshold acts on a signed center displacement on a 2^-15 grid.
"""
from pathlib import Path
import sys,os,math,json,hashlib
import numpy as np
HERE=Path(__file__).resolve().parent
A=HERE.parent
sys.path[:0]=[str(A/'paircost'),str(A/'new_linear'),str(A/'chair/fusion36')]
import fit as ft
from screen import inputx,second,wrap,reference,N
from numeric import main
from pairroute import observable
from exception import offset
def cubic(s,d,b=4,q=2):
    # For |s|<=4 the downshifted magnitude fits b-1 bits in ordinary cells.
    # The outer edge is clamped rather than extrapolated.
    z=min(18-b,17)
    m=np.minimum((np.abs(s)>>z),(1<<(b-1))-1)
    t=(2*m+1)<<(z-1)
    div=((d>>(8-q))<<(8-q))+(1<<(7-q))
    return np.sign(s)*((t**3+div*(1<<39))//(div<<40))
def solve(g,d,f=5,b=4,q=2,inject=0,mode='edge',extra=0,record=False,track=False,freeze=-20,digits=6,local=False):
    r=g<<f
    s=np.zeros_like(g)
    tag=np.zeros_like(g)
    rows=[]
    for j in range(5,-13,-1):
        a=np.where(r<0,-1,1)
        if record:rows.append((s,r))
        t=s+(a<<(j+12))
        # Quadratic part of the threshold. Only the change of 3s^2 enters the update.
        if mode=='edge':
            h=((3*t*t+(1<<(29-f)))>>(30-f))-((3*s*s+(1<<(29-f)))>>(30-f))
        elif mode=='step':h=(3*(t*t-s*s)+(1<<(29-f)))>>(30-f)
        elif mode=='joint':
            h=0
        if mode=='joint':
            change=(a*d*(1<<(j+12+18))+3*(t*t-s*s)+(1<<(29-f)))>>(30-f)
        else:
            change=h+a*((d<<(j+f)) if j+f>=0 else ((d+(1<<(-j-f-1)))>>(-j-f)))
        if j==freeze: anchor=t
        if j<freeze:
            p=17-digits
            k=((3*anchor+(1<<(p-1)))>>p)
            slope=(d<<digits)+k if not local else k
            count=digits-j-f
            val=(slope<<-count) if count<=0 else ((slope+(1<<(count-1)))>>count)
            if local:val+=((d<<(j+f)) if j+f>=0 else ((d+(1<<(-j-f-1)))>>(-j-f)))
            change=a*val
        if b and j>=inject and (track or j==inject):
            change+=(cubic(t,d,b,q)-(cubic(s,d,b,q) if track else 0))<<(f-5)
        r=r-change
        if extra>=0:
            width=j+10+f+extra
            rr=wrap(r,width)
            tag+=((rr!=r).astype(np.int64)<< (5-j))
            r=rr
        s=t
    D=-s-(r>=0)
    if record:return D,tag,rows+[(s,r)]
    return D,tag

def run_point(x,kw,code=(0,1,2),parity=1):
    k,n,q,d,g=inputx(x)
    D,tag=solve(g,d,**kw)
    p=second(D,d)
    if parity==2:
        U=(2*p+1)^np.array(code,dtype=np.int64)[np.maximum(k-7,0)]
    else:
        p^=np.array(code,dtype=np.int64)[np.maximum(k-7,0)]
        U=2*p+parity
    y,r=main(q,U)
    return k,q,D,p,U,y,r,tag

def screen(cases,N0=N):
    stats=[dict(kw=case,wrap=0,bad_y=0,bad_bound=0,max_ratio=0.,max_ue=0.,worst=0,example=[]) for case in cases]
    for i in range(0,N0,65536):
        x=np.arange(i+1,min(i+65536,N0)+1,dtype=np.int64)
        if N0<N and len(x)>256:x[256:]=np.random.default_rng(i).integers(257,N+1,len(x)-256)
        K,n,Q,d,g=inputx(x);ideal=2**27*(4*d/np.sqrt(n)-1)
        for t,kw in zip(stats,cases):
            k,q,D,p,U,y,r,tag=run_point(x,kw)
            rel=np.abs(y-2**36/np.sqrt(n))/(2**12/np.sqrt(n))
            bad=(y<1<<25)|(y>=1<<26)|(U<-(1<<19))|(U>=1<<19)
            ue=np.abs(U-ideal)
            idx=rel.argmax()
            if rel[idx]>t['max_ratio']:t.update(max_ratio=float(rel[idx]),worst=int(x[idx]))
            t['max_ue']=max(t['max_ue'],float(ue.max()))
            t['bad_bound']+=int(np.sum(bad));t['wrap']+=int(np.sum(tag!=0))
            t['bad_y']+=int(np.sum((rel>1)&(x>3)))
            if i==0:
                t['example']=[(int(x[i]),int(tag[i]),round(float(rel[i]),3)) for i in np.flatnonzero(bad|(rel>1))[:4]]
    for t in stats:print(t,flush=True)
    return stats

if __name__=='__main__':
    tests=[dict(extra=e,mode=mm) for e in (0,1) for mm in ('edge','step','joint')]
    screen(tests+[dict(extra=1,b=0),dict(f=6,extra=1),dict(f=6,extra=1,b=5)],65536)

