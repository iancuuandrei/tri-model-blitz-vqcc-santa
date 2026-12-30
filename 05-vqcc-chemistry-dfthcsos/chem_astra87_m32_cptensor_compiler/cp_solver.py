# SPDX-License-Identifier: Apache-2.0
"""Discrete solver for a terminal suffix. No training framework import or device calls."""
import ctypes as ct
from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment

BUDGETS=(135,149,170,183)
VARIANTS=('full35','full30','L6','L8','L12','M16','plant16')
PAIRS6=((1,3),(4,12),(2,8))
PAIRS12=((1,3),(2,7),(4,12),(8,13),(5,9),(6,10))
LOW32=(1,2,4,8,16,3,12,17,6,9,10,5,18,20,24,7)
def monomial(m,M):
    return sum(1<<l for l in range(M) if l&m==m)
def signed(q):return ((np.asarray(q,dtype=int)+32)%64)-32
def parity(x):return (x>>6)^((x>>5)&1)
def gauge(A,M):
    # A deterministic five-dimensional supplement to the affine span.
    h=np.arange((A+M-1)//M)
    return np.stack([(h&m)==m for m in (3,5,6,9,10)],axis=1).astype('u1')[np.arange(A)//M]
def replant(q,e,g):
    """Propagate output sign conventions backwards through a rooted tree."""
    y=np.asarray(q,dtype=np.int32).copy()
    f=np.zeros((len(q),y.shape[1]+1),bool)
    for k in reversed(range(y.shape[1])):
        a,b=e[k]
        v=np.where(f[:,a]!=f[:,b],-y[:,k],y[:,k])%128
        flip=parity(v)^g[:,k%5]
        y[:,k]=v^(flip<<6)
        f[:,a]^=flip.astype(bool)
    assert np.array_equal(parity(y),g[:,np.arange(y.shape[1])%5])
    return y.astype('u1')
def unpack_words(a):
    return (np.asarray(a,dtype='u8')[:,None]>>np.arange(0,35,7,dtype='u8')&127).astype('u1')
def pack_words(q):
    return np.asarray(q,dtype='u8')@(np.uint64(1)<<np.arange(0,35,7,dtype='u8'))
@lru_cache(None)
def kernel():
    dll=ct.CDLL(str(Path(__file__).with_name('kernels.dll')))
    P=ct.c_void_p;I=ct.c_int
    for name,args in {'prices':[I,I]+[P]*5,'common':[I,I,I]+[P]*5,
                      'greedy':[I]*5+[P]*9,'product':[I,I]+[P]*5+[I]}.items():
        fn=getattr(dll,name)
        fn.argtypes=args
        fn.restype=I if name=='greedy' else None
    return dll
def ptr(*xs):
    for x in xs:
        assert x.flags.c_contiguous
        yield x.ctypes.data
def prices(x,y,h,k,s):
    p=np.empty((*x.shape,s),'f4')
    assert x.shape==y.shape==h.shape==k.shape and x.shape[1]==5 and s in (64,128)
    tmp=[np.ascontiguousarray(t,dtype) for t,dtype in zip((x,y,h,k),('u1','u1','f8','f8'))]
    kernel().prices(x.size,s,*ptr(*tmp,p))
    return p
def common(x,h,d,s,fixed):
    n,t,_=x.shape
    x=np.ascontiguousarray(x,'u1'); h=np.ascontiguousarray(h,'f8')
    d=np.ascontiguousarray(d,'u1');fixed=np.ascontiguousarray(fixed,'u1')
    assert 2<=t<=15 and x.shape==(n,t,5) and s in (64,128)
    assert d.shape==(t-1,n,5) and fixed.shape==(5,) and x.shape==h.shape and np.max(d)<s
    out=np.empty_like(x)
    kernel().common(n,t,s,*ptr(x,h,d,fixed,out))
    return out
def shear_index(n,gates):
    z=np.arange(n,dtype='i4')
    for a,b in gates:
        assert 0<=b<5 and 0<=a<11 and a!=b
        z^=((z>>a)&1)<<b
    return z&31
def choose_shear(q,h,k):
    n=len(q)
    rng=np.random.default_rng(1087+k)
    d=(q[:,0]^q[:,1])&63
    # Correlation of the high-centered bit residual with a low-only offset.
    bits=((d[:,:,None]>>np.arange(6))&1)*2.-1
    w=(h[:,0]*h[:,1]/np.maximum(h.sum(axis=1),1e-30))[:,:,None]*(4.**np.arange(6))
    v=(bits*w).reshape(n,-1)
    group=np.arange(n)//32
    mu=np.add.reduceat(v,np.arange(0,n,32),axis=0)/np.bincount(group)[:,None]
    res=v-mu[group]
    best=None
    for trial in range(10):
        gates=[] if trial==0 else [(int(rng.integers(5,11)),int(j)) for j in rng.permutation(5)]
        idx=shear_index(n,gates)
        scores=np.zeros((32,30));np.add.at(scores,idx,res)
        merit=np.sum(np.abs(scores))
        if best is None or merit>best[0]:best=merit,gates
    return best[1]
def fit_cp(p,budget,L=31,*,gates=(),rounds=1):
    """Fit free high/low offsets plus binary rectangles. 31 denotes full M32."""
    n,lanes,s=p.shape
    assert n in (1473,1346,1219) and s in (64,128) and lanes==5 and L in (6,8,10,12,31)
    H=(n+31)//32
    basis=H-7-(5 if s==64 else 0)+(26 if L==31 else L-5)
    rank=budget-basis
    if not 0<=rank<=2048: raise ValueError('rank')
    idx=shear_index(n,gates)
    feat=np.array([monomial(m,32) for m in LOW32[:L]],'u4')
    hi=np.zeros((H,5),'u1');lo=np.zeros((32,5),'u1');d=np.zeros((n,5),'u1')
    u=np.zeros(rank,'u8');v=np.zeros(rank,'u4');w=np.zeros((rank,5),'u1')
    p=np.ascontiguousarray(p,'f4')
    count=kernel().greedy(n,s,L,rank,rounds,*ptr(feat,idx,p,hi,lo,d,u,v,w))
    valid=(u!=0)&(v!=0)&w.any(axis=1)
    # A zero term is dropped rather than charged as an improvement.
    return d,dict(kind='cp',L=L,s=s,gates=gates,basis=basis,rank=int(valid.sum()),
                  requested_rank=rank,greedy_count=count,hi=hi,lo=lo,u=u[valid],v=v[valid],w=w[valid])
def top_bits(m):
    return np.array([63-((1<<(6-(m+4-j)//5))-1) for j in range(5)],'u1')
def layout(method,budget):
    i=BUDGETS.index(budget)
    if method=='plant16':
        m=(11,13,16,18)[i];pairs=PAIRS12;high=50+m
    else:
        m=(17,22,29,16)[i];pairs=PAIRS6 if i!=3 else PAIRS12;high=80
    low=3 if len(pairs)==3 else 9
    keep=[m]*len(pairs)
    keep[-1]-=high+low+sum(keep)-budget
    assert 0<keep[-1]<=m+1
    if keep[-1]>m:keep[-1]=m
    masks=[top_bits(m) if method=='plant16' else top_bits(30)]
    for count in keep:masks.extend([top_bits(count)]*2)
    return m,high,low,pairs,keep,np.array(masks)
def product(p,method,budget):
    n,lanes,s=p.shape;assert s==64 and lanes==5 and n==1473
    m,high,low,pairs,keep,masks=layout(method,budget)
    L=2*len(pairs)
    feat=np.array([[(l&f)==f for l in range(16)] for f in [0]+[v for pair in pairs for v in pair]],'u1')
    coeff=np.zeros(((n+15)//16,L+1,5),'u1')
    d=np.zeros((n,5),'u1')
    packed=(masks.astype('u4')@(np.uint32(1)<<np.arange(0,30,6,dtype='u4'))).astype('u4')
    kernel().product(n,L,*ptr(feat,packed,p,d,coeff),6)
    return d,dict(kind=method,s=64,L=L,m=m,keep=keep,basis=high+low,rank=sum(keep),coeff=coeff,pairs=pairs)
def stiffness(q,e,w,o,dm,h0):
    u=dm.reconstruct_u_vectors(q/64,e)
    v=u[76:].reshape(w.shape[0],127,76)
    GG=(v@v.transpose(0,2,1))**2
    energy=w.transpose(0,2,1)@GG@w
    t=np.sum((w@energy)*w,axis=2).reshape(-1)
    prim=h0-np.einsum('rb,rbp,rbq->pq',np.sum(w*o[:,None],axis=-1),v,v,optimize=True)
    lam,V=np.linalg.eigh(prim)
    i,j=linear_sum_assignment(-abs(u[:76]@V))
    a=np.empty(76);a[i]=lam[j]**2
    h=np.r_[2*a,4*np.maximum(t,1e-15)+2*((w*o[:,None]).sum(2).ravel())**2]
    amp=np.ones_like(u);amp[:,1:]=0
    H=np.empty_like(q,dtype=float)
    for k,(i,j) in enumerate(e):
        H[:,k]=h*amp[:,i]*(np.pi/64)**2
        amp[:,j]=amp[:,i]*np.sin(q[:,k]*np.pi/64)**2
        amp[:,i]-=amp[:,j]
    return np.maximum(H,1e-21)
def terminal(e,H,n):
    free=[i for i,pair in enumerate(e) if not np.isin(pair,e[i+1:]).any()]
    # Build disjoint minimum-curvature chains. Only a terminal edge can move.
    t=min(n+1,len(free)//5)
    a=H[:,free]
    # Small joint support matters more than a small individual moment.
    rho=np.array([np.sum(a[:,j,None]*a/(a[:,j,None]+a),axis=0) for j in range(len(free))])
    np.fill_diagonal(rho,np.inf)
    groups=[]
    for group in range(5):
        i,j=np.unravel_index(rho.argmin(),rho.shape)
        groups.append([i,j])
        rho[[i,j],:]=np.inf;rho[:,[i,j]]=np.inf
    pool=[k for k in range(len(free)) if all(k not in g for g in groups)]
    for _ in range(t-2):
        m=np.stack([a[:,g[-1]] for g in groups],axis=1)
        v=np.array([[np.minimum(m[:,j],a[:,k]).sum() for k in pool] for j in range(5)])
        _,pick=linear_sum_assignment(v)
        for group,k in zip(groups,pick):group.append(pool[k])
        pool=[v for i,v in enumerate(pool) if i not in pick]
    order=[free[i] for layer in zip(*groups) for i in layer]
    return np.array([k for k in range(75) if k not in order]+order)
def cluster(q,H,n,M):
    """Capacity-constrained k-means on bit syndromes. Hungarian steps stay within each rho."""
    A=len(q)
    y=q[:,-5*(n+1):].reshape(A,n+1,5)
    h=H[:,-5*(n+1):].reshape(A,n+1,5)
    bits=(((y[:,1:]^y[:,:-1])[:,:,:,None]>>np.arange(6))&1).reshape(A,-1).astype(float)
    tau=(h[:,1:]*h[:,:-1]/(h[:,1:]+h[:,:-1]))
    weight=(tau[:,:,:,None] * (4.**np.arange(6))).reshape(A,-1)
    old=np.arange(A);grp=old//M
    limits=[0]+[76+127*r for r in range(1+(A-76)//127)]
    scores=[]
    for cycle in range(5):
        mu=np.add.reduceat((weight*bits)[old],np.arange(0,A,M),axis=0)/np.maximum(np.add.reduceat(weight[old],np.arange(0,A,M),axis=0),1e-30)
        mu=(mu>=.5)*1.
        scores.append(float(np.sum(weight[old]*(bits[old]-mu[grp])**2)))
        if cycle==4:break
        for a,b in zip(limits,limits[1:]):
            ij,inv=np.unique(grp[a:b],return_inverse=True)
            loss=(weight[a:b]*(1-2*bits[a:b]))@mu[ij].T
            _,p=linear_sum_assignment(loss[:,inv].T)
            old[a:b]=p+a
    assert np.array_equal(np.sort(old),np.arange(A))
    return old,scores
def prepare_layout(q,e,w,o,H,n,M,dm):
    order=terminal(e,H,n)
    e0=e[order];q0=q[:,order];h=H[:,order]
    take,stats=cluster(q0,h,n,M)
    z=replant(q0[take],e0,gauge(len(q),M))
    orig=dm.reconstruct_u_vectors(q/64,e)[take]
    now=dm.reconstruct_u_vectors(z/64,e0)
    err=float(np.max(abs(orig*np.sign(np.sum(orig*now,axis=1,keepdims=True))-now)))
    assert err<1e-13
    w0=w.reshape(-1,w.shape[-1])[take[76:]-76].reshape(w.shape)
    return z,e0,w0,o.copy(),h[take],dict(columns=order.tolist(),take=take.tolist(),row_proxy=stats,sign_max=err)
def plant_fixed(x,h,m):
    """One common low-bit residue per high bank, shared by every endpoint."""
    z=x.copy()
    fixed=63-top_bits(m)
    for j,f in enumerate(fixed):
        if not f:continue
        vals=signed(x[:,:,j])
        choices=np.arange(int(f)+1)
        nearest=choices+np.round((vals[:,:,None]-choices)/(int(f)+1))*(int(f)+1)
        nearest=np.clip(nearest,-32+choices,31-int(f)+choices)
        cost=np.sum((nearest-vals[:,:,None])**2*h[:,:,j,None],axis=1)
        arg=np.add.reduceat(cost,np.arange(0,len(z),16),axis=0).argmin(axis=1)
        z[:,:,j]=np.take_along_axis(nearest,arg[np.arange(len(z))//16,None,None],axis=2)[:,:,0].astype(int)&63
    return z,fixed
def project(q,H,n,method,budget,rounds=1):
    if method not in VARIANTS or budget not in BUDGETS or not 1<=n<=14:raise ValueError('layout')
    A=len(q);head=5*(14-n)
    assert A in (1473,1346,1219) and q.shape==H.shape==(A,75) and np.isfinite(H).all() and H.min()>=0 and q.min()>=0 and q.max()<128
    x=q[:,head:].reshape(A,n+1,5)
    h=H[:,head:].reshape(x.shape)
    s=128 if method=='full35' else 64
    g=parity(x)
    if s==64:
        M=16 if method in ('plant16','M16') else 32
        assert np.all(g==g[::M,:1][np.arange(A)//M])
    fixed=np.zeros(5,'u1')
    target=x
    if method=='plant16':target,fixed=plant_fixed(x,h,layout(method,budget)[0])
    ds=[];plans=[]
    for k in range(n):
        p=prices(target[:,k],target[:,k+1],h[:,k],h[:,k+1],s)
        if method in ('plant16','M16'):
            d,plan=product(p,method,budget)
        else:
            gates=choose_shear(x[:,k:k+2],h[:,k:k+2],k+15-n)
            d,plan=fit_cp(p,budget,int(method[1:]) if method.startswith('L') else 31,gates=gates,rounds=rounds)
        ds.append(d);plans.append(plan)
    out=common(target,h,ds,s,fixed)
    if s==64:out|=((out>>5)^g)<<6
    assert np.array_equal(((out[:,1:]^out[:,:-1])&(s-1)).transpose(1,0,2),np.asarray(ds))
    result=q.copy();result[:,head:]=out.reshape(A,-1)
    diff=((out.astype(int)-x+64)%128)-64
    return result,plans,float(np.sum(h*diff**2))



