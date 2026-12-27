# SPDX-License-Identifier: Apache-2.0
# Modified for the cold ADMM study. See NOTICE.wave10.
"""Exact offset elimination and alternating one-body projector/word fitting."""
from gate import *
from scipy.linalg import solve
from topology import decode_on
def correct(W,O,A0,Y,G,gap=3.914901):
    # This changes only the one direction in each copy space parallel to o_r.
    O=O.reshape(W.shape[0],W.shape[2])
    H=A0-unpack(O.ravel()@Y)
    d=np.linalg.eigvalsh(H)
    z=gap-G-np.sum(abs(d)-d)
    if z<=0:raise ValueError('infeasible projected gap')
    s=np.sqrt(.5*np.sum(O**2)/z)
    p=O/np.maximum(np.linalg.norm(O,axis=1,keepdims=True),1.e-30)
    R=W+(s-1)*(W@p[...,None])*p[:,None,:]
    assert np.max(abs((R@(O/s)[...,None])-(W@O[...,None])))<1e-12
    return R,O/s,H
def pow2(M):
    return M[...,i]*M[...,j]*fac
def offsets(A,Y,o,V,base,ridge=.00025):
    # For F=H-V^T Lambda(H) V, dF=(I-Pv^T Pe)dH where rows
    # of Pe encode exact spectral projectors in the isometric packing.
    H=A-unpack(o@Y)
    d,Q=np.linalg.eigh(H)
    rows,idx=linear_sum_assignment(-np.abs(V@Q))
    Pv=pow2(V[rows[np.argsort(idx)]])
    Pe=pow2(Q.T)
    J=Y-(Y@Pe.T)@Pv
    F=pack(H)-d@Pv
    Hn=J@J.T
    Hn.flat[::len(Hn)+1]+=ridge
    direction=solve(Hn,J@F-ridge*(o-base),assume_a='pos',check_finite=False)
    best=(np.linalg.norm(F),o)
    for scale in [1.,.6,.25,.1,.04]:
        cand=o+scale*direction
        err=assignment(A-unpack(cand@Y),V)
        if err<best[0]:best=(err,cand)
    return best
def fit_one(A,Y,o0,b,nrounds=9,seed=192):
    h=A-unpack(o0@Y)
    d,V=np.linalg.eigh(h)
    ow=words(encode(V.T),b)
    o=o0.copy()
    start=assignment(h,from_words(ow,b))
    ow,e1=polish(h,ow,b,steps=35,seed=seed)
    print('one',start,e1,flush=True)
    records=[dict(round=-1,e1=float(e1),delta=0.)]
    for k in range(nrounds):
        v=from_words(ow,b)
        err,o=offsets(A,Y,o,v,o0,ridge=.00032 if k<5 else .00009)
        h=A-unpack(o@Y)
        ow,e1=polish(h,ow,b,steps=13,seed=seed+k+1)
        records.append(dict(round=k,e1=float(e1),delta=float(np.linalg.norm(o-o0))))
        print('one gn',k,err,e1,np.linalg.norm(o-o0),flush=True)
        if e1<.0193:break
    return o,ow,records
def tilted_offset(A,Y,den,price,steps=125):
    # The dual interval for |h|-h+price*max(h,0) is [-price,2].
    x=den.copy();prev=x.copy()
    for k in range(steps):
        H=A+unpack((Y@x)@Y)
        d,Q=np.linalg.eigh(unpack(x)-H/7.5)
        nx=pack((Q*np.clip(d,-price,2.))@Q.T)
        x=nx+k/(k+3)*(nx-prev)
        prev=nx
    return -Y@prev


