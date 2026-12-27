# SPDX-License-Identifier: Apache-2.0
"""Paired, canonical, signed-grid codebook projection. Also used on M24."""
from lab import *
from scipy.optimize import linear_sum_assignment
lib=ctypes.CDLL(str(HERE/'trellis.dll'))
lib.project.argtypes=[ctypes.c_int]*3+[ctypes.c_void_p]*7+[ctypes.c_int,ctypes.c_double]
lib.project.restype=ctypes.c_int
def lookup(P):
    return np.bitwise_xor.reduce((((np.arange(64)[:,None]>>np.arange(6))&1)[None,:,:]*P[:,None,:]).astype('u2'),axis=2)
def parity(q,P):
    return np.bitwise_xor.reduce(lookup(P)[np.arange(q.shape[1]),q&63],axis=1)
def masks(k,seed,paired=True,lanes=5,mode=0):
    rng=np.random.default_rng(seed)
    P=np.zeros((lanes,6),dtype='u2')
    for j in range(lanes):
        d=min(k,6)
        order=rng.permutation(k)
        for t in range(d): P[j,t]=(1<<order[t])|sum(int(rng.integers(2))<<x for x in order[:t])
        if mode==1:P[j,d:]=rng.integers(0,1<<k,size=6-d)
    if mode==2:
        for j in range(lanes):
            b0=1<<(j%k) if j<k else int(rng.integers(1,1<<k))
            P[j,0]=b0
            P[j,1:]=rng.integers(0,1<<k,size=5)
    if k>6:
        P[:,:]=rng.integers(1,1<<k,size=P.shape)
    return np.tile(P,(2 if paired else 1,1))
def solve(q,g,h,P,k,goals=None,radius=6,floor=.03):
    q=np.ascontiguousarray(q,dtype='u1')
    g=np.ascontiguousarray(g,dtype='f8');h=np.ascontiguousarray(h,dtype='f8')
    n,m=q.shape
    L=np.ascontiguousarray(lookup(P),'u2')
    assert g.shape==h.shape==q.shape and L.shape==(m,64) and L.max()<1<<k and np.all(q>>6==(q>>5)&1)
    price=np.empty((n,1<<k))
    new=np.empty_like(q)
    if goals is not None:
        goals=np.ascontiguousarray(goals,'u2')
        assert goals.shape==(n,) and goals.max()<1<<k
    code=lib.project(n,m,k,q.ctypes.data,g.ctypes.data,h.ctypes.data,L.ctypes.data,price.ctypes.data,
                  None if goals is None else goals.ctypes.data,new.ctypes.data,radius,floor)
    if code or (price.max()>1e90 and goals is None):
        if radius!=63:return solve(q,g,h,P,k,goals,63,floor)
        raise ValueError(('infeasible',k,code,P))
    if goals is None:return price
    assert np.array_equal(parity(new,P),goals)
    return new,price[np.arange(n),goals]
def targets(a,m):
    tags=np.bitwise_count(a.astype('u2')[:,None]&np.asarray(m,'u2'))&1
    return (tags@(1<<np.arange(len(m)))).astype('u2')
def assignment(cost,block):
    size=len(cost); ix=np.arange(size)
    take=ix.copy()
    for i,arr in enumerate(cost.reshape(-1,block,block)):
        take[i*block:i*block+block]=i*block+linear_sum_assignment(arr.T)[1]
    return cost[take,ix%block].sum(),take
def match(plans,start,block,n,tag):
    a=np.arange(start,start+n); ir=np.arange(n)[:,None];ic=np.arange(n).reshape(-1,block).repeat(block,axis=0)
    cost=np.zeros((n,block))
    for p,t in zip(plans,tag): cost+=p['cost'][ir,t[ic]]
    return assignment(cost,block)
def search_assignment(plans,start,block,n,seed,tries=10):
    rng=np.random.default_rng(seed);a=np.arange(start,start+n)
    best=None
    for it in range(tries):
        mx=rng.choice(np.arange(1,64),size=sum(p['k'] for p in plans),replace=sum(p['k'] for p in plans)>63)
        if it%2:mx|=rng.integers(32,size=len(mx))<<6
        m=np.split(mx,np.cumsum([p['k'] for p in plans])[:-1])
        tags=[targets(a,t) for t in m]
        bill,take=match(plans,start,block,n,tags)
        if best is None or bill<best[0]:best=bill,take,m
    return best
def encode_words(q,g,h,plans,start,take=None,radius=6,floor=.03):
    n=len(q)
    if take is None:take=np.arange(n)
    out=q[take].copy();cost=np.zeros((n,len(plans)))
    for i,p in enumerate(plans):
        a=p["idx"];rows=take[:,None]
        tags=targets(np.arange(start,start+n),p['masks'])
        out[:,a],cost[:,i]=solve(q[rows,a],g[rows,a],h[rows,a],np.asarray(p['P']),p['k'],tags,radius,floor)
    return out,cost
def validate(q,plans,start=0):
    for p in plans:
        assert np.array_equal(parity(q[:,p['idx']],np.asarray(p["P"])),targets(np.arange(start,start+len(q)),p["masks"]))
    assert np.all(q>>6==(q>>5)&1)
def signed(q):return (q.astype(int)+64)%128-64
def plan_grid(q,g,h,groups,kmax=6,seed=720,tries=3):
    grid={};prices=np.zeros((len(groups),kmax+1))
    for j,idx in enumerate(groups):
        for k in range(1,kmax+1):
            best=np.inf
            for turn in range(min(tries,1 if k==1 else tries)):
                P=masks(k,seed+103*j+3*k+turn,len(idx)==10,mode=turn)
                cost=solve(q[:,idx],g[:,idx],h[:,idx],P,k)
                a=cost.mean(1)
                bill=np.sort(a)[:int(.89*len(a))].sum()+.025*a.sum()
                if bill<best:
                    best=bill;grid[j,k]=dict(idx=idx,P=P,k=k,cost=cost)
            prices[j,k]=best
    dp={0:(0.,())}
    for v in prices:
        tmp={}
        for count,(t,plan) in dp.items():
            for k,value in enumerate(v):
                if count+k not in tmp or t+value<tmp[count+k][0]:tmp[count+k]=t+value,plan+(k,)
        dp=tmp
    return grid,prices,dp
def choose(grid,profile,seed,n=1764,tries=10):
    pkg=[grid[j,k] for j,k in enumerate(profile) if k]
    bill,take,masks=search_assignment(pkg,76,63,n,seed,tries)
    return bill,take,[dict(P=p['P'],k=p['k'],idx=p['idx'],masks=m) for p,m in zip(pkg,masks)]