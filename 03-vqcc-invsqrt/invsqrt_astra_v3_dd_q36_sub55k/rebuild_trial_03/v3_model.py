"""Arithmetic and phase model for the Q36 DD pipeline. Apache-2.0."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
from pathlib import Path
import math, json, time, sys
import numpy as np
from scipy.optimize import linprog
import imodel
from bench_v3_frontends import div1_dd_s5,div2_19b_s8,eval_bit7_cr
ROOT=Path(__file__).resolve().parent
NX=3133452
def spans(n=NX,bs=98304):
    for i in range(0,n,bs):
        yield slice(i,min(n,i+bs))
def norm(x):
    k=(21-np.floor(np.log2(x)).astype('i8'))//2
    n=x<<(2*k)
    q=np.sqrt(n>>6).astype('i8')
    return k,q,n-16*(2*q+1)**2
def reference():
    file=ROOT/'targets.npz'
    if file.exists():
        z=np.load(file)
        return z['target'],z['tol']
    tgt=np.empty(NX,'u8'); tol=np.empty(NX,'i8')
    for sl in spans():
        r=[math.isqrt((1<<130)//x) for x in range(sl.start+1,sl.stop+1)]
        tgt[sl]=[((v+1)>>1)&((1<<64)-1) for v in r]
        tol[sl]=[v>>25 for v in r]
    np.savez(file,target=tgt,tol=tol)
    return tgt,tol
def chain(x,F):
    k,q,d=norm(x)
    f8=((k==8)|(k==9)).astype('i8')
    if F:
        signs=div1_dd_s5(q,d,F1=F)
    else:
        signs,_=imodel.div1(q,d,rows=17)
    m=19 if F else 18
    D=(1-signs[1])<<(m-1)
    for j in range(2,m): D+=signs[j]<<(m-j)
    D=imodel._wrap(D+(signs[m]^f8),m)
    del signs
    z=div2_19b_s8(q,D) if F else imodel.div2(q,D,rows=18)[0]
    _,P=imodel.quotient(z)
    return k,q,D,P
def load(F):
    cache=ROOT/f'frontend_{F}.npz'
    if cache.exists():
        z=np.load(cache)
        return [z[s] for s in ('k','q','D','P')]
    k=np.empty(NX,'i1'); q=np.empty(NX,'i4')
    D=np.empty(NX,'i4'); P=np.empty(NX,'i4')
    start=time.monotonic()
    for sl in spans():
        k[sl],q[sl],D[sl],P[sl]=chain(np.arange(sl.start+1,sl.stop+1),F)
    if F==4 and (ROOT/'m7_dd_f4_cache.npz').exists():
        old=np.load(ROOT/'m7_dd_f4_cache.npz')['P19']
        ix=np.flatnonzero(old!=P)
        print('cache mismatches',len(ix),ix[:16],P[ix[:10]],old[ix[:10]],flush=True)
    print('frontend',F,'range',P.min(),P.max(),'time',time.monotonic()-start,flush=True)
    np.savez(cache,k=k,q=q,D=D,P=P)
    return k,q,D,P
def table(F,h,cut=14):
    # A and B are disjoint groups of sign-pair products. The cubic uses the centre of each h-bit bin.
    P=np.arange(1<<19,dtype='i8')-(1<<18)
    if not F:
        C,mb=eval_bit7_cr(P,h,0)
        return C.astype('i4')
    z=[None]+[((P>>(19-j))&1)^(j>1) for j in range(1,16)]
    a=np.zeros_like(P); b=np.zeros_like(P)
    for i in range(1,9):
        for j in range(i+1,cut-i+1):
            t=a if j>8 else b
            t+=3*(1^z[i]^z[j])<<(16-i-j)
    sh=19-h
    p=((P>>sh)<<sh)+(1<<(sh-1))
    u=-p/float(1<<25)
    cubic=(1<<27)*(-5/16*u**3+35/128*u**4)
    a=(a+8)>>4
    b=np.floor(b/16+cubic+0.5).astype('i8')
    ideal=(1<<27)*np.expm1(-0.5*np.log1p(-P/float(1<<25)))-2*P
    bias=int(np.round(np.mean(ideal-a-b)))
    return (a+b+bias).astype('i4')
def words(k,q,U,save_y=False):
    """Actual low bits of V3. The last two lanes have seven positions including y27."""
    W=np.empty(len(q),'i8')
    Y=np.empty(len(q),'i4') if save_y else None
    for sl in spans(len(q)):
        ks=k[sl].astype('i8')
        y,_=imodel.main_div(q[sl].astype('i8'),U[sl].astype('i8'),tail=7,top=18)
        word=sum(y[i]<<(27-i) for i in range(3,28))
        if save_y:Y[sl]=word
        w=(((1<<36)-(1<<(26+ks))+(word<<ks))&((1<<36)-1))
        # Values below the last useful bit (uncontrolled garbage on the fine rotations).
        # Model the grouped router explicitly, including the two cyclic lane shifts.
        for ki in range(1,11):
            idx=np.flatnonzero(ks==ki)
            if not len(idx):continue
            val=w[idx] & ~((1<<ki)-1)
            for pos in range(ki):
                weight=36-pos
                j=weight%4
                g=(weight-12)//4
                t=(ki+j)//4
                def lane(i):
                    return 27 if i==6 else 3+4*i+(ki+j)%4
                if j<=1:
                    if g==6: r=27
                    elif g==5: r=27 if t&1 else lane(5)
                    else:r=lane(g+t)
                else:
                    r=lane((g+(t&1)+(2*(t>>1) if g<5 else 0))%7)
                val|=y[r][idx]<<pos
            w[idx]=val
        W[sl]=w
    return (W,Y) if save_y else W
def fit(W,tgt,tol,n,complement=True):
    """Continuous cutting planes, then check integer-rounded corrections on every input."""
    drop=33-n
    mask=(1<<33)-(1<<drop)
    # Complementing the fine rotations removes the constant T but also subtracts 2^(28+drop).
    whi=W&~((1<<drop)-1)
    nominal=(-(whi+(int(complement)<<drop))).astype('u8')<<np.uint64(28)
    e=(nominal-tgt).view('i8')
    f=((~W if complement else W)&mask)>>drop
    assert np.abs(e).max()<2**49, (np.argmax(abs(e))+1,e[:18],W[:18])
    start=320 if len(e)<100000 else 1000
    active=np.unique(np.r_[np.arange(96),np.argpartition(tol-abs(e),start)[:start],np.arange(0,len(e),16384)])
    scale=2.**28
    for it in range(40):
        A=((f[active,None]>>np.arange(n))&1).astype('f8')
        ab=np.c_[np.r_[A,-A],np.ones(2*len(active))]
        b=np.r_[tol[active]-e[active],tol[active]+e[active]]/scale
        res=linprog(np.r_[np.zeros(n),-1.],A_ub=ab,b_ub=b,bounds=(-8192,8192),method='highs',options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
        if not res.success:raise RuntimeError(res.message)
        dv=np.rint(res.x[:-1]*scale).astype('i8')
        err=e.copy()
        for a in range(0,n,11):
            d=dv[a:a+11]
            lut=np.zeros(1<<len(d),'i8')
            for j,dd in enumerate(d):lut[1<<j:2<<j]=lut[:1<<j]+dd
            err+=lut[(f>>a)&(len(lut)-1)]
        slack=tol-abs(err)
        m=int(slack.min())
        bound=float(res.x[-1]*scale)
        if m>=bound-n-2:break
        ix=np.argpartition(slack,900)[:900]
        active=np.union1d(active,ix[slack[ix]<bound-n-2])
    else: raise RuntimeError('No LP convergence')
    cr=n*(.56*math.log2(2.**64*n/(math.pi*m))+5.3)/4 if m>0 else None
    angles=[(-(1<<(28+drop+i))+(-1 if complement else 1)*int(dv[i]))%(1<<64) for i in reversed(range(n))]
    return dict(n=n,complement=complement,margin=m,bound=bound,c_rot=cr,worst=int(np.argmin(slack)+1),max_ratio=float((abs(err)/tol).max()),rounds=it+1,angles=angles)
def screen(F,h,cut=14,offs=(0,)):
    k,q,D,P=load(F)
    tgt,tol=reference()
    tab=table(F,h,cut)
    vals=np.flatnonzero(np.bincount(P+(1<<18),minlength=1<<19))
    raw=2*(vals-(1<<18))+tab[vals]
    coll=len(vals)-len(np.unique(raw))
    for off in offs:
        tag=f'F{F}_H{h}_C{cut}_O{off}'
        wr=np.count_nonzero(((raw+off)<-(1<<19))|((raw+off)>=(1<<19)))
        print(tag,'wrap',wr,'coll',coll,'min/max',raw.min()+off,raw.max()+off,flush=True)
        if wr: continue
        U=(P*2+tab[P+(1<<18)]+off)^(k>=9).astype('i4')
        W=words(k,q,U)
        for n in (32,33):
            r=fit(W,tgt,tol,n)
            print(tag,{k:v for k,v in r.items() if k!='angles'},flush=True)
            (ROOT/f'{tag}_r{n}.json').write_text(json.dumps(dict(**r,F=F,h=h,cut=cut,off=off,coll=int(coll),wrap=int(wr)),indent=2))
if __name__=='__main__':
    for F,h in [(4,5),(4,6),(5,5),(5,6),(0,5)]:
        screen(F,h)
