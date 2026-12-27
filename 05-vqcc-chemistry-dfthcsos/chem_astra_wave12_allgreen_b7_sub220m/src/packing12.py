# SPDX-License-Identifier: Apache-2.0
"""Rate-distortion constrained row relabelling on nine-position banks.

The one-body rows and each W block are permuted independently. A parity
check on each selected pair of batches is made additive in (bank, position),
with assignment costs from the actual incoming amplitudes, Y response, and
one-body eigenvalues. The changed chemical tensor is remeasured exactly.
"""
from evaluate import *
from dual import pack
from topology import decode_on
from parity import incoming
from refine import offsets,correct
from hashlib import sha256
from pathlib import Path
from scipy.optimize import linear_sum_assignment
def map9(A):
    a=np.arange(A)
    assert 1536<A<=1728
    if A<=1600:
        high=np.where(a<1472,a>>3,((a>>3)&7)|(((a&7)^np.where((a&512)!=0,0,7))<<3)|((a>>3)&64))
        return high,np.where(a<1472,a&7,8)
    mid=((a>>3)&7)|((a&6)<<2)
    high=np.where(a<1536,(a>>3&224)|mid,mid|((a&1)<<5)|(a&192))
    return high,np.where(a<1536,(a&1)|((a>>5)&6),8)
def bands(r,b):
    return [(0,76)]+[(76+i*b,76+i*b+b) for i in range(r)]
def prepare(z):
    ev=Evaluator()
    V=z['U'];W=z['W'];O=z['H2_I']-W.sum(1)
    E=z['tree_edges'];q=z['angle_words'].astype(np.int64)
    R,B,C=W.shape
    Y=makeY(V,W)
    H=ev.a-unpack(O.ravel()@Y)
    d,Z=np.linalg.eigh(H);u=decode_on(q,E)
    ri,ci=linear_sum_assignment(-abs(u[:76]@Z))
    assert np.array_equal(ri,np.arange(76))
    response=np.linalg.norm(W@Y.reshape(R,C,-1),axis=2).ravel()
    affine=(W@O[...,None]).ravel()
    mu1=np.r_[d[ci],affine];mu2=np.r_[np.zeros(76),response]
    amp=incoming(q,E);amp[amp<1.e-12]=0
    return ev,u,Y,O,mu1,mu2,amp
def assign(q,amp,mu1,mu2,groups,ks,seed,iters,rel=1.,masks=None):
    rng=np.random.default_rng(seed)
    N=len(q);h,l=map9(N)
    sets=[np.array([j for j in range((k-1)*5,(k+1)*5) if (masks is None or masks[ii]>>(j%5)&1)]) for ii,k in enumerate(ks)]
    assert len(np.unique(np.concatenate(sets)))==sum(map(len,sets))
    a=np.stack([amp[:,s].min(1) for s in sets],1)
    pick=np.stack([s[amp[:,s].argmin(1)] for s in sets],1)
    code=np.stack([np.bitwise_xor.reduce(q[:,s],axis=1)&1 for s in sets],1)
    wt=2*(np.pi/64)**2 * (rel*mu1**2+2*mu2**2)[:,None]*a**2
    # Extra curvature on costly changes gives the assignment an incentive
    # to distribute damage among many tiny nonzero incoming amplitudes.
    cost=wt**.78
    nbits=len(ks)
    b=np.arange(nbits)
    word=code@(1<<b)
    soft=np.zeros((N,1<<nbits))
    for j in b:soft+=cost[:,j,None]*(((word[:,None]^np.arange(1<<nbits))>>j)&1)
    low=rng.choice(1<<nbits,9,replace=nbits<4)
    if nbits==3:low=np.arange(9)%8
    high=rng.integers(1<<nbits,size=h.max()+1)
    order=np.arange(N);best=None
    for it in range(iters):
        goal=(low[l]^high[h])
        for start,end in groups:
            v=soft[start:end,goal[start:end]]
            ii,jj=linear_sum_assignment(v)
            order[jj+start]=ii+start
        err=soft[order,goal].sum()
        if best is None or err<best[0]:best=err,order.copy(),goal.copy(),low.copy(),high.copy()
        for x,y,P in [(h,l,high),(l,h,low)]:
            if it<3 and P is low:continue
            alt=goal^P[x]
            vals=np.zeros((len(P),1<<nbits))
            np.add.at(vals,x,soft[order[:,None],alt[:,None]^np.arange(1<<nbits)])
            P[:]=vals.argmin(1)
            goal=alt^P[x]
        if it%6==5:
            idx=rng.choice(len(high),30,False);high[idx]=rng.integers(1<<nbits,size=len(idx))
    error,order,goal,low,high=best
    edits=(word[order]^goal)[:,None]>>b&1
    rows,idx=np.nonzero(edits)
    cols=pick[order[rows],idx]
    return error,order,rows,cols,dict(k=ks,seed=int(seed),edits=len(rows),live=int(np.sum(amp[order[rows],cols]>0)),
        estimated_mHa=float(1000*np.sqrt((edits*wt[order]).sum())),low=low.tolist(),high=high.tolist())
def packing(src,dst,ks,runs=8,iters=20,rel=1.,model=None):
    z=dict(np.load(src+'.npz',allow_pickle=False));E=z['tree_edges'];q=z['angle_words'].astype(np.int64)
    W=z['W'];R,B,C=W.shape;ev,U,Y,O,mu1,mu2,amp=prepare(z)
    assert np.max(abs(U[76:]-z['U'].reshape(-1,76)))<1.e-12
    groups=bands(R,B);best=None
    for i in range(runs):
        ans=(model or assign)(q,amp,mu1,mu2,groups,ks,99171+i,iters,rel)
        if best is None or ans[0]<best[0]:best=ans
    _,order,rows,cols,info=best
    for a,b in groups:assert np.array_equal(np.sort(order[a:b]),np.arange(a,b))
    # Exact first-order choice between +1 and -1, then re-evaluate the
    # interacting changes in float64 using the original objective.
    H=ev.a-unpack(O.ravel()@Y);d,Z=np.linalg.eigh(H)
    res1=U[:76].T@(U[:76]*mu1[:76,None])-H
    res2=Y.T@Y-ev.v
    weighted=W@Y.reshape(R,C,-1)
    gu=2*mu1[:,None]*(U@res1)
    T=(weighted.reshape(-1,len(fac))@res2)
    gu[76:]+=4*np.einsum('ijk,ik->ij',unpack(T),U[76:])
    g=np.zeros_like(amp);t=np.ones((len(q),76))
    for k,(p,c) in enumerate(E):
        angle=q[:,k]*np.pi/64
        g[:,k]=t[:,p];t[:,c]=t[:,p]*np.sin(angle);t[:,p]*=np.cos(angle)
    for k in reversed(range(75)):
        p,c=E[k];a=q[:,k]*np.pi/64
        g[:,k]*=np.cos(a)*gu[:,c]-np.sin(a)*gu[:,p]
        gu[:,p]=np.cos(a)*gu[:,p]+np.sin(a)*gu[:,c]
    v=q[order].copy();w=W.reshape(-1,C)[order[76:]-76].reshape(W.shape)
    v[rows,cols]=(v[rows,cols]+np.where(g[order[rows],cols]>=0,-1,1))%128
    h,l=map9(len(v))
    if model is None:
        for b,k in enumerate(ks):
            x=np.bitwise_xor.reduce(v[:,5*(k-1):5*(k+1)],axis=1)&1
            assert np.all(x==((np.asarray(info['low'])[l]^np.asarray(info['high'])[h])>>b&1))
    else:
        for i,k in enumerate(ks):
            parity=(v[:,5*(k-1):5*k]^v[:,5*k:5*(k+1)])&1
            x=np.bitwise_xor.reduce(parity*np.asarray(info['checks'][i]),axis=1)
            assert np.all(x==(np.asarray(info['low'][i])[l]^np.asarray(info['high'][i])[h]))
    u=decode_on(v,E)
    Y2=makeY(u[76:].reshape(R,B,76),w)
    # A small offset correction is usually sufficient. Keep the best joint iterate.
    cand=None;o=O.ravel()
    for trial in range(7):
        a,b,H=correct(w,o,ev.a,Y2,ev.g0)
        y=makeY(u[76:].reshape(R,B,76),a)
        res=metrics(H,ev.g0,a,b,u[:76],np.linalg.norm(y.T@y-ev.v))
        key=max(res['error_1']-.01988,res['error_2']-.01991,0),res['error_2']
        if cand is None or key<cand[0]:cand=key,a,b,res,trial
        if key[0]==0:break
        _,o=offsets(ev.a,Y2,o,u[:76],O.ravel(),ridge=.001 if trial<2 else .0001)
    key,a,b,rec,trial=cand
    info.update(moved=int((order!=np.arange(len(v))).sum()),cost=float(best[0]),trial=trial,**rec)
    z.update(U=u[76:].reshape(R,B,76),W=a,H2_I=a.sum(1)+b,angle_words=v)
    path=Path(dst+'.npz');np.savez(path,**z)
    info.update(sha256=sha256(path.read_bytes()).hexdigest())
    Path(dst+'.json').write_text(json.dumps(info,indent=2))
    print(dst,{k:v for k,v in info.items() if k not in ('low','high','sha256')},flush=True)
    return rec
if __name__=='__main__':
    for job in sys.argv[1:]:
        src,dst,ks,*cfg=job.split(':')
        packing(src,dst,list(map(int,ks.split(','))),*map(int,cfg))
