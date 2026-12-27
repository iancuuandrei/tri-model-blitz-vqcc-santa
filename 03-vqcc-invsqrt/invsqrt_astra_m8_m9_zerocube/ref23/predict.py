# SPDX-License-Identifier: Apache-2.0
"""Fit integer Walsh predictors verified on complete intervals, never sampled."""
from decode import *
import sys

def domain(cfg):
    m,cr=cfg['s'][:2]
    b=27-m;L=cfg['L']
    H=coefficients(cfg)[0].astype(np.int32)
    d=(2<<m)+1
    if cr:lo=-(1<<27)//d-16;hi=-lo
    else:
        lo=-((1<<26)*(2*d+1)//(d*d))-16
        hi=((1<<26)*(2*d-1)//(d*d))+16
    p=np.arange(lo&~1,hi+1,2,dtype=np.int32)
    u=p+H[(p>>L)+len(H)//2]
    ok=(u>=-(1<<(b-1)))&(u<1<<(b-1))
    return p[ok],u[ok],b,L

def wave(y):
    a=y.astype(float).copy()
    for i in range(len(y).bit_length()-1):
        z=a.reshape(-1,2,1<<i)
        h=z[:,0,:].copy();w=z[:,1,:].copy()
        z[:,0,:]=(h+w)*.5
        z[:,1,:]=(h-w)*.5
    return a

def solve_envelope(m,cr,lo,hi,A,B,s,post):
    bits=27-m-B
    keys=np.arange(1<<bits)
    X=((keys^(1<<(bits-1)))-(1<<(bits-1))+.5)*2.**(B-27)
    # Continuous extension across the unoccupied extreme intervals.
    if cr:y=X**2/(1.+X if post else 1.-X)
    elif not post:y=(1-2*X)**(-.5)-1-X
    else:y=X-.5*(1-(1+X)**-2)
    a=wave(y*2.**(27-A+s))
    k=np.rint(-2*a).astype(i64)
    k[0]=0
    active=np.flatnonzero(k)
    x=np.array([np.bitwise_count(keys&i)&1 for i in active]).astype(i64)
    weight=k[active]; val=weight@x
    def goodness(v):
        l=int((lo-v).max());h=int((hi-v).min())
        return h-l,(l+h)//2
    # Coordinate polish to squeeze the range before adding a guard.
    best,z=goodness(val)
    for it in range(6):
        opt=best;pick=None
        for i,row in enumerate(x):
            for d in (-1,1):
                g,_=goodness(val+d*row)
                if g>opt: opt=g;pick=i,d
        if not pick:break
        i,d=pick;weight[i]+=d;val+=d*x[i];best,z=goodness(val)
    if best<0:return
    # Sparsify by dropping whole coefficients and signed low digits.
    for i in np.argsort(abs(weight)):
        for t in range(int(abs(weight[i])).bit_length(),0,-1):
            t=1<<t
            delta=int(round(weight[i]/t)*t-weight[i])
            if not delta:continue
            g,j=goodness(val+delta*x[i])
            if g>=0:
                weight[i]+=delta;val+=delta*x[i];best,z=g,j;break
    assert np.all((val+z>=lo)&(val+z<=hi))
    return dict(A=A,B=B,s=s,post=post,bias=z,terms={int(i):int(w) for i,w in zip(active,weight) if w},gap=best)

def synth(cfg,D,A,B,post):
    m,cr=cfg['s'][:2]
    p,u,b,L=D
    key=((u if post else p) >> B)&((1<<(b-B))-1)
    for s in range(1,min(A,9)):
        # D lies in [floor(U/step) - floor(P/M)*2^s - 2^(s+1)+1, floor(U/step) - floor(P/M)*2^s].
        r=(u>>(A-s))-((p>>A)<<s)
        lo=np.full(1<<(b-B),-2**30,np.int32)
        hi=np.full(len(lo),2**30,np.int32)
        np.maximum.at(lo,key,r-(2<<s)+1)
        np.minimum.at(hi,key,r)
        if np.any(lo>hi):continue
        row=solve_envelope(m,cr,lo,hi,A,B,s,post)
        if row:return row

def run(name):
    cfg=config(name)
    D=domain(cfg)
    p,u,b,L=D
    mx=int((u-p).max())
    last=mx.bit_length()
    print(name,len(p),int((u-p).min()),mx,'end',last,flush=True)
    mid=[] if last-L<=5 else [(last+L)//2]
    chain=[L,*mid,last]
    pred=[]
    for A,B in zip(chain,chain[1:]):
        pair=[]
        for post in (0,1):
            r=synth(cfg,D,A,B,post)
            if not r:print('FAILED',A,B,post,flush=True);return
            print(r['A'],r['B'],post,'guard',r['s'],'gap',r['gap'],'terms',len(r['terms']),'bias',r['bias'],flush=True)
            pair.append(r)
        pred.append(pair)
    cfg.update(pred=pred,dom=[int(p.min()),int(p.max()),mx])
    Path(str(name).replace('sel','plan')).write_text(json.dumps(cfg,indent=2))
if __name__=='__main__':
    for job in sys.argv[1:]:run(job)
