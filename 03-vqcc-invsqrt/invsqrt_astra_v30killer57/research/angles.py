# SPDX-License-Identifier: Apache-2.0
"""HiGHS cutting plane solve followed by a full unsigned integer separation."""
import math, numpy as np
from scipy.optimize import linprog
import warnings
warnings.filterwarnings("ignore",message="Unrecognized options detected")
def scatter(w,angles):
    y=np.zeros(len(w),dtype=angles.dtype)
    for i in range(0,len(angles),11):
        a=angles[i:i+11]
        h=np.arange(1<<len(a))
        b=((h[:,None]>>np.arange(len(a)))&1)@a
        y+=b[(w>>i)&(len(h)-1)]
    return y
def lp(w,target,tol,bits=33,fast=False):
    first=33-bits
    err=((w.astype(np.uint64)<<28)-target).view(np.int64)
    def worst(z,p=150):
        return np.argpartition(z,p)[:p]
    ix=np.unique(np.r_[worst(tol-abs(err),350),worst(-abs(err)/tol,240),np.arange(165)])
    scale=2.**24
    c=np.r_[np.zeros(bits),-1.]
    for turn in range(32):
        A=((w[ix,None]>>np.arange(first,33))&1).astype(float)
        res=linprog(c,A_ub=np.c_[np.r_[A,-A],np.ones(2*len(ix))],
            b_ub=np.r_[tol[ix]-err[ix],tol[ix]+err[ix]]/scale,
            bounds=[(-5e7,5e7)]*bits+[(None,None)],method='highs',options={'threads':1,'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
        assert res.success,res
        upper=-res.fun*scale
        if fast and upper<0:return dict(bound=upper)
        a=np.r_[np.zeros(first),res.x[:-1]*scale]
        sl=tol-np.abs(err+scatter(w,a))
        if sl.min()>=upper-1:break
        ix2=np.unique(np.r_[ix,worst(sl)])
        if len(ix2)==len(ix):
            assert sl.min()>=upper-10
            break
        ix=ix2
    delta=np.rint(a).astype(np.int64)
    e=np.abs(err+scatter(w,delta))
    z=tol-e
    margin=int(z.min())
    cost=bits*(.56*math.log2(2**64*bits/(max(1,margin)*math.pi))+5.3)/4
    return dict(bound=upper,margin=margin,worst_x=int(z.argmin())+1,ratio=float(np.max(e/tol)),
        charge=cost if margin>0 else None,bits=bits,delta=delta.tolist(),
        angles=[int(d)+(1<<(28+i)) if i>=first else 0 for i,d in enumerate(delta)],
        bias=0,mask=[False]*33,mode=4,add_t=False,complement=False)
