# SPDX-License-Identifier: Apache-2.0
"""Signed-digit correction as integer weights of parities. No sampled lookup tables."""
import json,sys,itertools
from pathlib import Path
import numpy as np
from functools import lru_cache

def terms(tag,guard,depth,clock,rounder=0):
    m=1<<guard
    coeff={}
    factor=1.5 if tag!='root' else 1
    for i,j in itertools.combinations(range(1,13),2):
        if i+j<=depth:
            a=m*factor*2**(13-i-j)
            coeff[i,j]=int(np.floor(a+.5)) if rounder==0 else int(np.floor(a))
    # Cube of sum sigma_j*2^-j, with sigma_j = 1 - 2 z_j
    fac=8 if tag=='root' else 20
    sq=sum(4**-j for j in range(1,clock+1))
    for j in range(1,clock+1):
        a=2*m*fac*2**-j*(3*sq-2*4**-j)
        coeff[j,]=int(np.floor(a+.5))
    for s in itertools.combinations(range(1,clock+1),3):
        a=12*m*fac*2**(-sum(s))
        coeff[s]=int(np.floor(a+.5))
    return {t:w for t,w in coeff.items() if w}

def correction(coef,const,guard,trim=()):
    t=np.arange(-2048,2048)
    z=[None]+[(t<0).astype(np.int64)]+[(~t>>(12-j))&1 for j in range(2,13)]
    a=np.full(len(t),const,np.int64)
    for g,v in coef.items():
        a-=v*np.bitwise_xor.reduce([z[j] for j in g],axis=0)
    if trim:
        l,r=trim
        idx=t+2048
        bit=lambda m: (np.bitwise_count(idx&m).astype(np.int64)^(m>>12))&1
        a-=bit(l)&bit(r)
    return ((a>>guard)&~1)|(t&1)

def classify(h,nb,high,sig,post=True):
    # Complete support, including both extreme low words. Low=0..254 even.
    t=np.arange(-2048,2048)
    M=1<<(8-sig)
    d=np.arange(0,256,M)
    low=h[:,None]+d[None,:]
    # Enumerate both sides of each residue boundary exactly.
    ys=np.arange(0,256,M)[:,None]+np.array([0,M-2])[None,:]
    stops=np.concatenate([(h[:,None]+np.array([0,254])),
       np.broadcast_to(ys.reshape(1,-1),(4096,ys.size))+256*(h[:,None]>>8),
       np.broadcast_to(ys.reshape(1,-1),(4096,ys.size))+256*((h[:,None]>>8)+1)],axis=1)
    lo=(stops-h[:,None])&~1
    ok=(lo>=0)&(lo<256)
    t0=np.broadcast_to(t[:,None],ok.shape)[ok]
    l=lo[ok]+h[:,None].repeat(ok.shape[1],1)[ok]
    a=l>>8
    idx=(t0+a<2048)&(t0+a>=-2048)
    t0,l,a=t0[idx],l[idx],a[idx]
    z=(l&255)>>(8-sig)
    out=np.full(1<<(high+sig+nb),-99,np.int64)
    for hh in ([t0,t0+a] if post else [t0+a]):
        key=(hh^(hh>>15))>>(11-high)
        key=(((key<<sig)|z)<<nb)|(a&((1<<nb)-1))
        out[key]=a>>nb
    for hh in ([t0,t0+a] if post else [t0+a]):
        key=(hh^(hh>>15))>>(11-high)
        key=(((key<<sig)|z)<<nb)|(a&((1<<nb)-1))
        if not np.all(out[key]==a>>nb):return
    return out

def configs(tag):
    for guard,depth,clock,rounder in ([(0,13,4,0),(0,13,5,0),(1,14,5,0)] if tag=='root'
         else [(1,14,6,0),(1,14,5,0),(1,14,6,1),(1,13,6,0),(1,14,7,0),(0,13,5,0)]):
        coef=terms(tag,guard,depth,clock,rounder)
        # Least-squares intercept against the analytic envelope.
        a=correction(coef,0,guard)
        p=(np.arange(-2048,2048)+.5)*128
        if tag=='root':
            y=p*p/2.**25+p**3/2.**51-1
        else:y=p*p*1.5/2.**25+2.5*p**3/2.**51+1
        c0=int(np.rint(((y-a).mean())*(1<<guard)))
        for delta in [0,-1,1,-2,2,-3,3]:
            const=c0+delta
            h=correction(coef,const,guard)
            yield (tag,guard,depth,clock,rounder,const),h

def from_config(config):
    tag,g,d,k,r,b,*trim=config
    cov=terms(tag,g,d,k,r)
    return cov,correction(cov,b,g,trim)

def run(tag):
    from screen import Chart,brief,TEMP
    chart=Chart(tag)
    kept=0
    for cfg,h in configs(tag):
        code=(0,1,3,2)
        chart.prepare(h,code,2)
        if chart.wrap:continue
        hi=next(((s,j) for s in range(5) for j in range(3,8) if classify(h,2,j,s) is not None),None)
        lo=next(((s,j) for s in range(1,5) for j in range(4,9) if classify(h,1,j,s,False) is not None),None)
        print(cfg, 'hi',hi,'lo',lo,flush=True)
        if hi is None or lo is None:continue
        r=chart.fit()
        print(brief(r),flush=True)
        if not r['rejected']:
            r.update(config=cfg,hi=hi,lo=lo)
            (TEMP/f'affine_{tag}_{kept}.json').write_text(json.dumps(r,indent=2))
            kept+=1
            if kept>=2:break
if __name__=='__main__':
    for q in sys.argv[1:]:run(q)
