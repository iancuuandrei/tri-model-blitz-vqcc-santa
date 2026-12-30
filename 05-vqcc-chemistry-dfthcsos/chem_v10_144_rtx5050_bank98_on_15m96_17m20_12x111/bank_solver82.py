# Modified by Astra #144 for dynamic shapes and bounded RTX search.
# SPDX-License-Identifier: Apache-2.0
"""NumPy/C++ bank solver for 5 x 7-bit post-sign words. No process settings,
GPU queries, imports of training code or working-directory changes. CPU only.
Pass physical post-sign prev and next (A,5), and per-word curvature (A,5).
For a fractional target specify signed bins in units pi/64. A permutation maps
new slot to source row. Carry all other columns and W with the permutation.
"""
from pathlib import Path
import ctypes as ct
from functools import lru_cache
import numpy as np
from shape144 import B144

@lru_cache(None)
def _lib():
    lib=ct.CDLL(str(Path(__file__).with_name('bank_solver82_v2.dll')))
    p=ct.c_void_p;i=ct.c_int
    lib.fit82.argtypes=[i,i,i,p,p,p,p,p,i,ct.c_uint32,p,p,p]
    lib.fit82.restype=i
    lib.angle82.argtypes=[i,p,p,p];lib.angle82.restype=None
    lib.prices82.argtypes=[i,i,p,p,p,p];lib.prices82.restype=i
    return lib
def _ptr(x):return None if x is None else x.ctypes.data

def null(A):
    """Row basis for the right kernel over GF(2)."""
    a=np.asarray(A,dtype='u1').copy()&1
    piv=[]
    for j in range(a.shape[1]):
        k=len(piv); candidates=np.flatnonzero(a[k:,j])
        if not len(candidates):continue
        i=k+candidates[0];a[[i,k]]=a[[k,i]]
        rows=a[:,j].astype(bool);rows[k]=False
        a[rows]^=a[k];piv.append(j)
    free=np.setdiff1d(np.arange(a.shape[1]),piv)
    v=np.eye(a.shape[1],dtype='u1')[free]
    if piv:v[:,piv]=a[:len(piv),free].T
    return v
def features(L):
    """F[0]=0, columns form the nonconstant part of the low code."""
    l=np.arange(16)[:,None]
    if L in (6,8):
        mask=np.array([1,2,4,8,3,12,5,10])[:L]
        return ((l&mask)==mask).astype('u1')
    if L==15:return np.eye(16,dtype='u1')[:,1:]
    if L not in (10,12):raise ValueError('L must be 6, 8, 10, 12 or 15')
    quads=[[0,1,8,9],[2,3,10,11],[4,5,12,13],[6,7,14,15],[0,2,8,10]]
    a=np.zeros((16-L,16),'u1');a[0,0]=1
    for i,c in enumerate(quads[:15-L],1):a[i,c]=1
    return null(a).T.copy()
def output_basis(m,seed=82):
    """Dense parity checks across words. For k=6, each lane is invertible."""
    if not 14<=m<=30:raise ValueError('m must lie in 14..30')
    rng=np.random.default_rng(seed)
    k=30-m
    while True:
        H=rng.integers(0,2,(k,30),dtype='u1')
        if k>=6:
            for j in range(5):
                x=H[:,j*6:j*6+6]
                while len(null(x)):x[:]=rng.integers(0,2,x.shape,dtype='u1')
        P=null(H)
        if len(P)==m:return P

def signed(q):return ((np.asarray(q,dtype=int)+32)%64)-32
def pack5(x):
    return ((np.asarray(x,'u4')&63)@(1<<np.arange(0,30,6,dtype='u4'))).astype('u4')
def unpack5(d):
    return ((np.asarray(d,'u4')[...,None]>>np.arange(0,30,6,dtype='u4'))&63).astype('u1')
def physical(x,prev):
    x=np.asarray(x,'u1')&63;prev=np.asarray(prev,'u1')
    g=(prev>>6)^((prev>>5)&1)
    return x|(((x>>5)^g)<<6)
def angle_costs(target,H):
    """H includes the factor (pi/64)^2. Targets are signed, not modulo 64."""
    y=np.ascontiguousarray(target,'f8');h=np.ascontiguousarray(H,'f8')
    if y.shape!=h.shape or y.ndim!=2 or y.shape[1]!=5 or not np.isfinite(y).all() or not np.isfinite(h).all() or (h<0).any():
        raise ValueError('finite [A,5] targets and nonnegative weights required')
    cost=np.empty(y.shape+(64,),'f8')
    _lib().angle82(len(y),_ptr(y),_ptr(h),_ptr(cost))
    return cost
def _lookup(P):
    a=np.asarray(P,dtype='u1')
    if a.ndim!=2 or a.shape[1]!=30 or not 14<=len(a)<=30 or np.max(a)>1:raise ValueError('P shape or entries')
    h=null(a)
    if len(h)!=30-len(a):raise ValueError('P is rank deficient')
    v=(np.arange(64)[:,None]>>np.arange(6))&1
    chk=(h.T@(1<<np.arange(len(h)))).reshape(5,6)
    return np.bitwise_xor.reduce((v[None]*chk[:,None]).astype('u2'),axis=2).copy()
def syndrome(x,P):
    table=_lookup(P)
    return np.bitwise_xor.reduce(table[np.arange(5),np.asarray(x)&63],axis=-1)
def prices(cost,P,return_words=True):
    """Exact minimum per output syndrome. Stream large cases a bank at a time."""
    lookup=_lookup(P);cost=np.ascontiguousarray(cost,'f8')
    if cost.ndim!=3 or cost.shape[1:]!=(5,64) or not np.isfinite(cost).all():raise ValueError('cost must be finite [A,5,64]')
    n=len(cost);s=1<<(30-len(P))
    if n*s>20_000_000:raise ValueError('stream rows in smaller batches')
    a=np.empty((n,s),'f8');b=np.empty((n,s),'u4') if return_words else None
    if _lib().prices82(n,30-len(P),*map(_ptr,(lookup,cost,a,b))):raise ValueError('trellis')
    return a,b

def materialize(delta,P,L):
    """Recover c and V and verify the full legal domain including any tail."""
    F=features(L)

    piv=[]
    for l,row in enumerate(F):
        if len(null(np.vstack([F[piv],row]).T))==0:piv.append(l)
    assert len(piv)==L and sorted(piv)==piv
    def inverse(x):
        n=len(x);y=np.hstack([x,np.eye(n,dtype='u1')])
        for i in range(n):
            k=i+np.flatnonzero(y[i:,i])[0];y[[i,k]]=y[[k,i]]
            hit=y[:,i].astype(bool);hit[i]=False;y[hit]^=y[i]
        return y[:,n:]
    # For a partial bank only the legal low pivots are data.
    m=len(P)
    # Pick independent payload columns by row reduction.
    Q=P.copy();cols=[]
    for j in range(30):
        i=len(cols);k=np.flatnonzero(Q[i:,j])
        if not len(k):continue
        t=i+k[0];Q[[i,t]]=Q[[t,i]]
        hit=Q[:,j].astype(bool);hit[i]=False;Q[hit]^=Q[i];cols.append(j)
    assert len(cols)==m
    d=(np.asarray(delta,'u4')[:,None]>>np.arange(30))&1
    c=d[::16].astype('u1');z=np.zeros((len(c),16,30),'u1')
    z.reshape(-1,30)[:len(d)]=d^np.repeat(c,16,axis=0)[:len(d)]
    V=(inverse(F[piv])@z[:,piv][:,:,cols]@inverse(P[:,cols]))&1
    rebuilt=(c[:,None]^(F@V@P)&1).reshape(-1,30)[:len(d)]
    if not np.array_equal(rebuilt,d):raise AssertionError('not in F x P affine bank')
    return c,V

def fit_costs(prev,cost,P,L,groups=None,steps=96,seed=82):
    """Fit c,V with any nonnegative whole-word costs [A,5,64].
    steps=0 freezes row order. Group IDs default to FeMoCo B=127.
    The general structured search is heuristic, every returned bank is legal.
    """
    prev=np.asarray(prev)
    if prev.ndim!=2 or prev.shape[1]!=5 or prev.dtype.kind not in 'ui' or prev.min()<0 or prev.max()>127:raise ValueError('7-bit prev [A,5]')
    n=len(prev);P=np.ascontiguousarray(P,dtype='u1');_lookup(P)
    f=np.ascontiguousarray(features(L)@(1<<np.arange(L)),'u2')
    bp=np.ascontiguousarray(P@(1<<np.arange(30)),'u4')
    p=pack5(prev);cost=np.ascontiguousarray(cost,'f8')
    if cost.shape!=(n,5,64) or not np.isfinite(cost).all() or cost.min()<0:raise ValueError('cost')
    if groups is None:groups=np.maximum(-1,(np.arange(n)-76)//B144)
    g=np.ascontiguousarray(groups,'i4')
    if g.shape!=(n,):raise ValueError('group shape')
    order=np.empty(n,'i4');out=np.empty(n,'u4');bill=np.empty(((n+15)//16,2),'f8')
    if _lib().fit82(n,L,len(P),*map(_ptr,(f,bp,p,cost,g)),steps,seed,*map(_ptr,(order,out,bill))):raise ValueError('bank problem')
    assert np.array_equal(np.sort(order),np.arange(n)) and np.array_equal(g,g[order])
    gauge=(prev>>6)^((prev>>5)&1)
    if not np.array_equal(gauge,gauge[order]):raise ValueError('replant M16 gauge before permutation')
    q=physical(unpack5(out^p[order]),prev)
    exact=cost[order[:,None],np.arange(5),q&63].sum()
    assert np.isclose(exact,bill[:,1].sum(),rtol=1e-10,atol=1e-25)
    c,V=materialize(out,P,L)
    return dict(words=q,order=order,c=c,V=V,P=P,loss=exact,before=bill[:,0].sum(),bill=bill)
def fit(prev,post,H,m=22,L=6,P=None,groups=None,steps=96,seed=82,target=None):
    if P is None:P=output_basis(m,seed)
    if L==15:return fit_full(prev,post,H,P,groups,0,target)
    if target is None:target=signed(post)
    return fit_costs(prev,angle_costs(target,H),P,L,groups,steps,seed)

def curvature(q,edges,W,one_values):
    """Exact squared Frobenius Jacobian norms per bin of the shifted tensors.
    one_values are matched ideal eigenvalues, in submitted row order.
    The two-body rows target error_2, one-body rows target error_1.
    This is Gauss-Newton curvature, not the residual-dependent full Hessian.
    """
    w=np.asarray(W,float);q=np.asarray(q,float);r,b,c=w.shape
    n=q.shape[1]+1;edges=np.asarray(edges,int)
    if q.shape!=(n+r*b,n-1) or edges.shape!=(n-1,2) or np.shape(one_values)!=(n,):raise ValueError('shape')
    co=np.cos(q*(np.pi/64));si=np.sin(q*(np.pi/64))
    u=np.zeros((len(q),n));u[:,0]=1.;amp=np.empty_like(q)
    for k,(i,j) in enumerate(edges):
        amp[:,k]=u[:,i];u[:,j]=amp[:,k]*si[:,k];u[:,i]=amp[:,k]*co[:,k]
    H=np.empty_like(q);H[:n]=2*(np.asarray(one_values)[:,None]*amp[:n])**2
    v=u[n:].reshape(r,b,n)
    # B_i=sum_c w_ic X_c, represented via the projector Gram.
    K=v@v.transpose(0,2,1);a=w@w.transpose(0,2,1)
    mass=np.einsum('rij,rij->ri',a@(K**2),a).ravel()
    z=((a*K)@v).reshape(-1,n)
    for k in range(n-2,-1,-1):
        i,j=edges[k]
        jac=co[n:,k]*z[:,j]-si[n:,k]*z[:,i]
        H[n:,k]=(4*mass+8*jac**2)*amp[n:,k]**2
        z[:,i]=co[n:,k]*z[:,i]+si[n:,k]*z[:,j]
    return np.maximum(H,0)*(np.pi/64)**2



def joint(price,labels=None,passes=4):
    """Solve common-P L15 chains on banks of 16. price[b,a,s] is node
    b's cost of syndrome s at address a. Returns (bank labels, row syndromes,
    row costs). At each update the hidden shared syndrome is solved exactly.
    """
    z=np.ascontiguousarray(price,'f8')
    if z.ndim!=3 or not np.isfinite(z).all():raise ValueError('finite [nodes,A,syndromes] required')
    d,n,s=z.shape
    shape=((n+15)//16,d)
    t=np.zeros(shape,'u2') if labels is None else np.array(labels,'u2',order='C',copy=True)
    if t.shape!=shape or np.max(t)>=s:raise ValueError('label shape or range')
    u=np.empty(n,'u2');v=np.empty(n,'f8')
    f=_lib().joint82
    f.argtypes=[ct.c_int]*4+[ct.c_void_p]*4;f.restype=ct.c_int
    if f(n,d,s,passes,*map(_ptr,(z,t,u,v))):raise ValueError('unsupported chain')
    return t,u,v


def fit_full(prev,post,H,P,groups=None,rounds=0,target=None,invariant_payload=False):
    """L=15 exact per-bank solver. Optional cross-bank Hungarian reassignment.

    With rounds=0 keep rows fixed. Otherwise moves are confined to equal
    (group,gauge) values. Only set invariant_payload=True when BOTH endpoint
    payloads are invariant under replanting the destination sign gauge. Replant
    the rest of the table and move W before applying the returned words.
    For larger than 14 check bits the fixed-order solver streams one bank.
    """
    prev=np.asarray(prev);post=np.asarray(post)
    if prev.shape!=post.shape or prev.ndim!=2 or prev.shape[1]!=5 or len(prev)==0:
        raise ValueError('expect nonempty [A,5] words')
    for v in (prev,post):
        if v.dtype.kind not in 'ui' or v.max()>127 or v.min()<0:raise ValueError('7-bit words required')
    gauge=(prev>>6)^((prev>>5)&1)
    if not np.array_equal(gauge,(post>>6)^((post>>5)&1)):raise ValueError('transition changes gauge')
    if target is None:target=signed(post)
    cost=angle_costs(target,H)
    n=len(prev);a=np.arange(n)
    if len(cost)!=n or rounds<0:raise ValueError('rows/rounds')
    tags=syndrome(prev,P);s=1<<(30-len(P));idx=np.arange(s)
    order=a.copy();lab=np.empty(n,'i4')
    if groups is None:groups=np.maximum(-1,(a-76)//B144)
    g=np.asarray(groups)
    if g.shape!=(n,):raise ValueError('group shape')
    if rounds:
        from scipy.optimize import linear_sum_assignment
        if n*s>25_000_000:raise ValueError('use rounds=0 for large trellises')
        if not invariant_payload:g=np.unique(np.column_stack((g,gauge)),axis=0,return_inverse=True)[1]
        bill=np.empty((n,s))
        for st in range(0,n,128):
            sl=slice(st,st+128)
            v,_=prices(cost[sl],P,False)
            bill[sl]=np.take_along_axis(v,idx^tags[sl,None],axis=1)
        for it in range(rounds+1):
            for st in range(0,n,16):
                sl=slice(st,st+16)
                lab[sl]=bill[order[sl]].sum(0).argmin()
            if it==0:before=bill[a,lab].sum()
            if it==rounds:break
            take=a.copy()
            for group in np.unique(g):
                sub=a[g==group];mat=bill[sub[:,None],lab[sub]]
                take[sub]=sub[linear_sum_assignment(mat.T)[1]]
            if np.array_equal(take,order):break
            order=take
        del bill
    else:before=0.
    out=np.empty(n,'u4');loss=0.
    for st in range(0,n,16 if not rounds else 128):
        sl=slice(st,st+(16 if not rounds else 128));t=order[sl]
        v,d=prices(cost[t],P)
        if not rounds:lab[sl]=np.take_along_axis(v,idx^tags[t,None],axis=1).sum(0).argmin()
        take=(np.arange(len(t)),lab[sl]^tags[t])
        out[sl]=d[take];loss+=v[take].sum()
    c,V=materialize(out^pack5(prev[order]),P,15)
    return dict(words=physical(unpack5(out),prev),order=order,c=c,V=V,P=P,loss=loss,
                before=before if rounds else loss,labels=lab[::16])


def fit_pair(prev,post,Hprev,Hpost,m=24,L=12,P=None,groups=None,steps=512,seed=82):
    """Lock one delta allowing both endpoints to move. All 64 x 64 word
    combinations are priced, then optimized on the legal bank. A change to
    prev also changes the entering transition. Do not use next to a frozen
    transition unless that transition is rechecked.
    """
    prev=np.asarray(prev);post=np.asarray(post)
    if prev.shape!=post.shape or prev.ndim!=2 or prev.shape[1]!=5 or len(prev)==0:
        raise ValueError('expect nonempty [A,5] words')
    for v in (prev,post):
        if v.dtype.kind not in 'ui' or v.max()>127 or v.min()<0:raise ValueError('7-bit words required')
    gauge=(prev>>6)^((prev>>5)&1)
    if not np.array_equal(gauge,(post>>6)^((post>>5)&1)):raise ValueError('transition changes gauge')
    if P is None:P=output_basis(m,seed)
    x=angle_costs(signed(prev),Hprev);y=angle_costs(signed(post),Hpost)
    if x.shape!=y.shape or len(x)!=len(prev):raise ValueError('weight shape')
    a=np.arange(64);price=np.empty_like(x);winner=np.empty(x.shape,'u1')
    for st in range(0,len(x),32):
        sl=slice(st,st+32)
        obj=x[sl,:,None,:]+y[sl][:,:,a[:,None]^a]
        price[sl]=obj.min(-1);winner[sl]=obj.argmin(-1)
    # costs are indexed directly by D, represented as a transition from
    # a zero payload with the same gauge.
    result=fit_costs(gauge.astype('u1')<<6,price,P,L,groups,steps,seed)
    d=result['words']&63;take=result['order']
    v=winner[take[:,None],np.arange(5),d]
    result.update(prev=physical(v,prev),words=physical(v^d,prev))
    return result

def extend(prev,tail,Hprev,Htail,P,L,seed=82):
    """Add a constrained transition before a frozen chain of XORs.
    prev is [A,5]. tail is [A,nodes,5] with the existing XOR relations.
    H arrays weight the desired physical words. To score a previously
    modified tail against its unmodified targets use extend_costs directly.
    """
    t=np.asarray(tail);h=np.asarray(Htail)
    if t.ndim!=3 or t.shape!=h.shape or t.shape[2]!=5:raise ValueError('tail shape')
    return extend_costs(prev,t,angle_costs(signed(prev),Hprev),
        [angle_costs(signed(t[:,k]),h[:,k]) for k in range(t.shape[1])],P,L,seed)
def extend_costs(prev,tail,left,right,P,L,seed=82):
    """Aggregate a fixed tail into one endpoint, then lock a new delta."""
    tail=np.asarray(tail);prev=np.asarray(prev);left=np.asarray(left)
    if tail.ndim!=3 or tail.shape[0]!=len(prev) or tail.shape[1]!=len(right) or not len(right) or tail.shape[2]!=5:
        raise ValueError('tail shape')
    if prev.shape!=(len(tail),5) or left.shape!=(len(prev),5,64):raise ValueError('left shape')
    for v in (prev,tail):
        if v.dtype.kind not in 'ui' or v.max()>127 or v.min()<0:raise ValueError('7-bit words required')
    gauge=(prev>>6)^((prev>>5)&1)
    if not np.all(gauge[:,None]==((tail>>6)^((tail>>5)&1))):raise ValueError('transition changes gauge')
    a=np.arange(64);t=np.zeros_like(left,dtype=float);rel=(tail^tail[:,:1])&63
    for j,f in enumerate(right):
        if np.shape(f)!=t.shape:raise ValueError('right costs')
        t+=np.take_along_axis(f,rel[:,j,:,None]^a,axis=2)
    bill=np.empty_like(t);winner=np.empty(t.shape,'u1')
    for i in range(0,len(prev),32):
        sl=slice(i,i+32)
        v=left[sl,:,None,:]+t[sl][:,:,a[:,None]^a]
        bill[sl]=v.min(3);winner[sl]=v.argmin(3)
    r=fit_costs(gauge.astype('u1')<<6,bill,P,L,steps=0,seed=seed)
    delta=r['words']&63
    u=winner[np.arange(len(prev))[:,None],np.arange(5),delta]
    r.update(prev=physical(u,prev),words=physical(u^delta,prev),tail=physical(rel^(u^delta)[:,None],tail))
    return r
