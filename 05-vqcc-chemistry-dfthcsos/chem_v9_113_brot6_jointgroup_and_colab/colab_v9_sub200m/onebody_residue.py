# SPDX-License-Identifier: Apache-2.0
"""One-body quantization. The optional tiny native loop evaluates exact
rank-two objective changes. All matching and scoring is in double precision.
"""
import numpy as np
from pathlib import Path
from scipy.optimize import linear_sum_assignment
import ctypes as ct
import sys
from shared_residue import chart,fit,parity,check,depths,plan,validate

def decode(q,edges,bits=7):
    v=np.zeros((len(q),len(edges)+1))
    v[:,0]=1.
    for j,(p,c) in enumerate(edges):
        t=q[:,j]*(np.pi/(1<<(bits-1)))
        v[:,c]=v[:,p]*np.sin(t)
        v[:,p]*=np.cos(t)
    return v

def match(rows,H):
    lam,v=np.linalg.eigh(H)
    idx=linear_sum_assignment(-np.abs(rows@v))[1]
    return lam[idx],idx

def assign(H,edges,carrier,levels,bits=7):
    """Match eigenvectors to addresses, pricing the best residue of each
    individual row under that address's five carrier bits."""
    val,col=np.linalg.eigh(H)
    patterns,inverse=np.unique(carrier,axis=0,return_inverse=True)
    words=[]; losses=[]
    for pat in patterns:
        x,a,mid=chart(col.T,edges,pat,bits)
        q,r,loss=fit(x,a,mid,levels,bits)
        words.append(q)
        losses.append(loss*val**2)
    which=linear_sum_assignment(np.asarray(losses)[inverse])[1]
    return np.asarray(words)[inverse,which],which

def lock(q,edges,carrier,levels,weights=None,bits=7):
    """Nearest projection of a previous solution into a new nested code."""
    x,w,mid=chart(decode(q,edges,bits),edges,carrier,bits)
    # At exact zeros the reverse chart is not unique. Preserve old words.
    half=1<<(bits-1)
    x=((q.astype(int)-mid+half)%(2*half))-half
    return fit(x,w if weights is None else weights,mid,levels,bits)[0]

def evaluate(q,edges,H,bits=7):
    u=decode(q,edges,bits)
    ev,idx=match(u,H)
    return np.linalg.norm((u.T*ev)@u-H),ev,idx

def anneal(q,edges,carrier,levels,H,rounds=100,pairs=20,start=0.,end=0.,seed=1,ev=None,bits=7):
    """One block of CPU word descent. At zero temperature both signs are
    tested. At positive temperature use geometric cooling and Metropolis.
    Return the actual rematched loss, never the stale assignment proxy.
    """
    binary='moves.dll' if sys.platform=='win32' else 'moves.so'
    if np.shape(q)!=(76,75) or not Path(__file__).with_name(binary).is_file():
        return numpy_moves(q,edges,carrier,levels,H,rounds,pairs,start,end,seed,ev,bits)
    if bits not in (6,7,8): raise ValueError("native annealer supports 6 to 8 bits")
    check(q,levels,carrier,bits)
    e=np.ascontiguousarray(validate(edges),np.int32)
    if e.shape!=(75,2) or q.shape!=(76,75) or H.shape!=(76,76) or (start>0 and end<=0):
        raise ValueError('requires 76 by 75 and valid cooling schedule')
    if len(levels)!=14 or np.any((np.asarray(levels)<0)|(np.asarray(levels)>3)):
        raise ValueError('invalid depth')
    if ev is None:
        ev=match(decode(q,e,bits),H)[0]
    ev=np.ascontiguousarray(ev,np.float64)
    if ev.shape!=(76,):raise ValueError('eigenvalue length')
    lo=1<<(bits-2)
    y=np.ascontiguousarray((q.astype(int)+lo)%(4*lo)-lo,np.int32)
    d=np.ascontiguousarray(depths(levels),np.int32)
    target=np.ascontiguousarray(H,np.float64)
    dll=ct.CDLL(str(Path(__file__).with_name(binary)))
    fn=dll.anneal
    fn.argtypes=[ct.c_void_p]*5+[ct.c_int,ct.c_int,ct.c_double,ct.c_double,ct.c_uint64,ct.c_int]
    changes=fn(*(x.ctypes.data for x in (y,e,d,ev,target)),rounds,pairs,start,end,seed,bits)
    result=y.astype(int)%(1<<bits)
    check(result,levels,carrier,bits)
    loss,_,_=evaluate(result,e,H,bits)
    return result,loss,changes

def budget(H,w,o,base):
    """base = E_upper - ecore + electrons * beta. o is the native offset."""
    ev=np.linalg.eigvalsh(H)
    gap=base+abs(ev).sum()-ev.sum()+.5*np.square(o).sum()
    lam=abs(ev).sum()+.25*np.square(abs(w).sum(1)+abs(o+w.sum(1))).sum()
    return gap,np.sqrt(max(0.,gap*(2*lam-gap))) if 0<gap<2*lam else np.inf

def bend(rows,H,w,o,X,base,limit=46.95,ridge=.001,max_norm=.06):
    """One regularized GN step on native offsets. Use the eigenvalue
    derivatives and differentiate the gap too. Project the trust step
    against both normalizations. Rematch on every backtracking trial.
    X can be folded to (RC, N*N). H and X are treated as immutable.
    """
    from scipy.linalg import cho_factor,cho_solve
    n=len(rows)
    X=X.reshape(-1,n*n)
    ev,V=np.linalg.eigh(H)
    idx=linear_sum_assignment(-abs(rows@V))[1]
    ev=ev[idx]
    V=V[:,idx].T
    P=(rows[:,:,None]*rows[:,None,:]).reshape(n,-1)
    E=ev@P-H.ravel()
    diag=X@(V[:,:,None]*V[:,None,:]).reshape(n,-1).T
    J=X-diag@P
    G=J@J.T
    G.flat[::len(G)+1]+=ridge
    g=o.ravel()+2*diag[:,ev<0].sum(1)
    b=o+w.sum(1)
    dl=(.5*(np.sign(b)*abs(w).sum(1)+b)).ravel()-diag@np.sign(ev)
    c=cho_factor(G,overwrite_a=True,check_finite=False)
    A=np.stack((g,dl),axis=1)
    z=cho_solve(c,np.column_stack((-J@E,A)),check_finite=False)
    step=z[:,0]
    # Keep both changes zero at first order. Exact feasibility below.
    step-=z[:,1:]@np.linalg.lstsq(A.T@z[:,1:],A.T@step,rcond=1e-12)[0]
    step*=min(1.,max_norm/max(1e-30,np.linalg.norm(step)))
    delta=(step@X).reshape(n,n)
    best=np.linalg.norm(E)
    out=(H,o,best,0.)
    for scale in (1.,.6,.35,.2,.1,.05,.025,.01):
        h=H-scale*delta
        a=o+scale*step.reshape(o.shape)
        gap,eff=budget(h,w,a,base)
        if not (gap>3.914898 and eff<limit):continue
        loss=np.linalg.norm(match(rows,h)[0]@P-h.ravel())
        if loss<best:
            best=loss
            out=h,a,loss,scale*np.linalg.norm(step)
    return out

def solve(H,edges,carrier,levels,bits=7,previous=None,seed=91,rounds=280,offset=None):
    """Return a guarded solution at a single stage. A continuation warm
    start competes with a fresh Hungarian solution after local descent.
    offset is (w,native_offset,X,E_upper-ecore+ne*beta) or None.
    """
    init,_=assign(H,edges,carrier,levels,bits)
    candidates=[init]
    if previous is not None:
        candidates.append(lock(previous,edges,carrier,levels,bits=bits))
    rng=np.random.default_rng(seed)
    trace=[]
    def run(q,h,count,pairs,t=0.):
        a,b,n=anneal(q,edges,carrier,levels,h,count,pairs,t,t*.007,
                     int(rng.integers(1<<32)),bits=bits)
        trace.append((float(b),int(n)))
        return a,b
    z,loss=min((run(q,H,38,45) for q in candidates),key=lambda p:p[1])
    for t in (6.e-7,1.8e-7):
        a,_=run(z,H,rounds,18,t*4.**(7-bits))
        a,l=run(a,H,55,80)
        if l<loss:z,loss=a,l
    o=None
    if offset is not None:
        w,o,X,base=offset
        for step in range(5):
            H,o,loss,norm=bend(decode(z,edges,bits),H,w,o,X,base)
            a,l=run(z,H,30,50)
            if l<loss:z,loss=a,l
            if norm==0:break
    check(z,levels,carrier,bits)
    return z,H,o,loss,trace

def numpy_moves(q,edges,carrier,levels,H,rounds,pairs,start,end,seed,ev,bits):
    """Portable reference path for small problems and machines without a DLL.
    For 76 orbital production runs build moves.cpp first.
    """
    e=validate(edges)
    n=len(e)+1
    if q.shape!=(n,n-1) or H.shape!=(n,n) or (start>0 and end<=0):
        raise ValueError('incompatible one-body dimensions or temperature')
    check(q,levels,carrier,bits)
    y=q.astype(int).copy()
    v=decode(y,e,bits)
    if ev is None:ev=match(v,H)[0]
    D=(v.T*ev)@v-H
    rng=np.random.default_rng(seed)
    d=depths(levels,n-1)
    stride=1<<d
    changes=0
    for sweep in range(rounds):
        temp=start*(end/start)**(sweep/max(1,rounds-1)) if start else 0
        for i in rng.permutation(n):
            A=D-ev[i]*np.outer(v[i],v[i])
            moves=[([j],[sign*stride[j]]) for j in rng.permutation(n-1) for sign in (-1,1)]
            for _ in range(pairs):
                ix=rng.choice(n-1,size=2,replace=False)
                moves.append((ix,stride[ix]*rng.choice([-1,1],size=2)))
            for lane in range(5):
                ix=np.flatnonzero((np.arange(n-1)%5==lane)&(d>0))
                if len(ix):moves.append((ix,rng.choice([-1,1])))
            for ix,delta in moves:
                trial=y[i].copy()
                trial[ix]=(trial[ix]+delta)%(1<<bits)
                if (parity(trial[ix],bits)!=parity(y[i,ix],bits)).any():continue
                z=decode(trial[None],e,bits)[0]
                diff=2*ev[i]*((z-v[i])@A@(z+v[i]))
                if diff<0 or (temp and rng.random()<np.exp(-diff/temp)):
                    v[i]=z
                    y[i]=trial
                    changes+=1
            D=A+ev[i]*np.outer(v[i],v[i])
    check(y,levels,carrier,bits)
    return y,evaluate(y,e,H,bits)[0],changes
