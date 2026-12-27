# SPDX-License-Identifier: Apache-2.0
"""Native VQCC inverse square root checker and cutting-plane angle fit.
The final decision always uses signed integer arithmetic modulo 2**64.
"""
from pathlib import Path
import math, json, os, sys
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:
    os.environ[k]='1'
import numpy as np
from scipy.optimize import linprog
from fractions import Fraction
N=3133452
U=1<<64
MASK=U-1
S=1<<27
def reference():
    file=Path('ref.npz')
    if not file.exists():
        r=np.fromiter((math.isqrt((1<<130)//x) for x in range(1,N+1)),dtype=object,count=N)
        trg=np.array([((i+1)>>1)&MASK for i in r],dtype='u8')
        tol=np.array([i>>25 for i in r],dtype='i8')
        np.savez(file,trg=trg,tol=tol)
        return trg,tol
    with np.load(file) as h: return h['trg'],h['tol']
def powers(angles):
    return [int(x)%U for x in angles]
def classes(angles):
    return sum(bool(a%(1<<61)) for a in angles), sum((a%(1<<62))==(1<<61) for a in angles)
def quant(word,angles):
    out=np.zeros(len(word),np.uint64)
    for i in range(0,len(angles),8):
        tab=np.array([sum(int(a) for j,a in enumerate(angles[i:i+8]) if b>>j&1)%U for b in range(256)],dtype=np.uint64)
        out+=tab[((word>>i)&255).astype('u1')]
    return out
def metrics(error,tol,angles):
    used=np.abs(error).view('u8')
    slack=tol-used.view('i8')
    # The unique abs(-2^63) case is represented by 2^63 as an unsigned value.
    ratio=used/tol
    m=int(slack.min())
    r,t=classes(angles)
    return dict(margin=m,worst_x=int(ratio.argmax())+1,worst_ratio=float(ratio.max()),
                tight_x=int(slack.argmin())+1,failed=int((slack<0).sum()),rotations=r,T=t,
                charge=(float((r*(0.56*math.log2(U*r/(math.pi*m))+5.3)+t)*.25) if m>0 and r else (t/4 if m>0 else None)))
def design(w,ids): return ((w[:,None]>>np.array(ids,dtype=np.uint64))&1).astype(float)
def separate(w,e,tol,coeff,ids):
    # Evaluate corrections without a dense 3.13M x n matrix.
    adjust=np.zeros(len(w))
    c=np.zeros(64)
    c[ids]=coeff
    for i in range(0,64,8):
        if not np.any(c[i:i+8]): continue
        lut=design(np.arange(256,dtype='u8'),range(8))@c[i:i+8]
        adjust+=lut[((w>>i)&255).astype('u1')]
    return (tol/S)-np.abs((e.astype(float)/S)+adjust)
def fit(w,base,ref=None,ids=None,max_iter=80):
    if ref is None: ref=reference()
    target,tol=ref
    w=np.asarray(w,dtype='u8')
    assert len(base)<=64 and len(w)==N
    if ids is None: ids=[i for i,a in enumerate(base) if a%(1<<61)]
    e=(quant(w,base)-target).view('i8')
    assert e.max()<1<<59 and e.min()>-(1<<59), (int(e.min()),int(e.max()))
    nominal=metrics(e,tol,base)
    seen=np.zeros(N,bool)
    seen[::1907]=True
    seen[:64]=True
    slack=separate(w,e,tol,np.zeros(len(ids)),ids)
    for it in range(max_iter):
        # Bidirectional active rows, plus one per interval to expose rare scales.
        ix=np.argpartition(slack,511)[:512]
        seen[ix]=True
        inds=np.flatnonzero(seen)
        A=design(w[inds],ids)
        rhs=np.hstack([tol[inds]-e[inds],tol[inds]+e[inds]]).astype(float)/S
        mat=np.column_stack([np.vstack([A,-A]),np.ones(2*len(inds))])
        opt=linprog([0]*len(ids)+[-1],A_ub=mat,b_ub=rhs,bounds=[(None,None)]*(len(ids)+1),
                    method='highs',options={'presolve':True,'dual_feasibility_tolerance':1e-8,'primal_feasibility_tolerance':1e-8})
        if not opt.success: raise RuntimeError(opt.message)
        delta=opt.x[:-1]
        slack=separate(w,e,tol,delta,ids)
        gap=float(opt.x[-1]-slack.min())
        if gap<5e-7: break
    if gap>=5e-7: raise RuntimeError(f'LP not converged {gap}')
    angles=list(base)
    for i,c in zip(ids,delta): angles[i]=int(base[i])+round(c*S)
    err=(quant(w,angles)-target).view('i8')
    val=metrics(err,tol,angles)
    val.update(nominal=nominal,angles=angles,lp_rows=len(inds)*2,lp_iterations=it+1,lp_upper_units=float(opt.x[-1]*S),lp_gap_units=gap*S)
    return val
def word36(mag):
    # Ordinary unsigned positive phase, angular bits 2^-36 ... 2^-1.
    return mag.astype('u8')&((1<<36)-1),[1<<(28+i) for i in range(36)]
if __name__=='__main__':
    r=reference()
    print(len(r[0]),r[0][:5],r[1][:5])
    x=np.arange(1,N+1)
    mag=np.rint((1<<36)/np.sqrt(x)).astype('u8')
    print(fit(*word36(mag),ref=r))
