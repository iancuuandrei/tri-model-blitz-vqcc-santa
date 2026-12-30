# SPDX-License-Identifier: Apache-2.0
"""Direct low phase from r6 before the last sign. Change what is sent to the router."""
from angle_lp import *
from itertools import product
def tables(w):
    # Extract the exact signed pre-digit r6, both low routed words,
    # and prices with their bit zero replaced by an in-flight sign.
    y=w['Y'].astype(I); k=w['k'].astype(I)
    r=w['end'].astype(I)
    d=w['q'].astype(I)
    s=1-((y>>1)&1)
    r=(r+(1-2*s)*((1+((d>>6)&1))<<1))&7
    a=(r>>2)&1; b=((r>>1)&1)^s
    old=a^(b&(1^((d>>6)&1)))
    assert np.array_equal(old,y&1)
    fixed=np.minimum(k,7);tap=(fixed^(fixed>>1))&1
    base=(observable(y&-2,k)&-2).astype(U)
    dif=(observable(y|1,k)&-2).astype(U)^base
    # r6 bit 2 must be part of the linear update for reversible use of this wire.
    return base,dif,a,b,s,old,tap,(r>>1)&1,r&1,d,k
def func(h,mask):
    base,dif,a,b,s,old,tap,r1,r0,d,k=h
    x=a.copy()
    for j,f in enumerate([s,r1,(d>>6)&1,(d>>5)&1,(d>>4)&1,r0,(d>>3)&1,np.ones_like(a)]):
        if (mask>>j)&1:x^=f
    return x
def variant(h,mask,phase):
    base,dif,a,b,s,old,tap,r1,r0,d,k=h
    m=old if mask==-1 else func(h,mask)
    ph=(old if phase==-1 else (m if phase>=256 else func(h,phase)))
    mk=3 if phase<256 else phase-256
    v=ph.copy()
    for i in range(3):
        if mk>>i&1:v^=(np.minimum(k,7)>>i)&1
    return (base^(dif&(-m).astype(U)))|v.astype(U)
def fullwords(w,mask,phase):
    W=np.empty(N,U)
    for x in chunks(65536):
        W[x-1]=variant(tables(w[x-1]),mask,phase)
    return W
def errs(w,word):
    t=refs()
    z=(word<<28)+(w['oct'].astype(U)<<61)
    return (z-t[:,0]).view(I),t[:,1].view(I)
def pool(w):
    e,t=base_errors(w);start=critical(w,e,t,164);del e,t
    a=json.loads((BASE/'receipts/phase_stream_candidates.json').read_text())
    path=[v[0]-1 for r in a['full_checks'].values() for v in r['dual']]
    return np.unique(np.r_[start,path]).astype(I)
def go():
    w=get()
    subset=pool(w);x=w[subset]
    tar=refs()[subset]
    h=tables(x)
    def bound(m,phase):
        W=variant(h,m,phase)
        e=((W<<28)+(x['oct'].astype(U)<<61)-tar[:,0]).view(I)
        try:
            r=solve_lp(W,e,tar[:,1].view(I),33)
            return r['upper']
        except (ValueError,RuntimeError):return -1.e15
    a=[]
    for mask in range(256):
        for ph in (259,-1):
            a.append([bound(mask,ph),mask,ph])
    print('prelim',sorted(a,reverse=True)[:6],flush=True)
    ids=sorted({r[1] for r in sorted(a,reverse=True)[:18]})
    for mask in ids:
        for ph in list(range(256,264))+[0,1,2,3,7,128,129,130,131,135]:
            if ph!=259:a.append([bound(mask,ph),mask,ph])
    results=[]
    best=-1e12
    learn=subset
    for idx,(first,m,p) in enumerate(sorted(a,reverse=True)):
        if first<=max(best+10,0):break
        subset=learn;x=w[subset];tar=refs()[subset];h=tables(x)
        v=bound(m,p)
        if v<max(best,0):continue
        ww=fullwords(w,m,p);e,t=errs(w,ww)
        try:report=full_fit(ww,e,t,33,subset,stop=-math.inf)
        except Exception as ex:
            print(m,p,'LP fail',str(ex),flush=True);continue
        del ww,e,t
        if report['rejected']:continue
        best=max(report['min_margin'],best)
        results.append(dict(mask=m,phase=p,fit=report))
        print('full',idx,m,p,report['min_margin'],len(learn),flush=True)
        learn=np.unique(np.r_[learn,[o[0]-1 for o in report['dual']]])
    write('tail_end',dict(N=N,fit=results,bounds=sorted(a,reverse=True),start=len(pool(w)),end=len(learn)))
if __name__=='__main__':go()
