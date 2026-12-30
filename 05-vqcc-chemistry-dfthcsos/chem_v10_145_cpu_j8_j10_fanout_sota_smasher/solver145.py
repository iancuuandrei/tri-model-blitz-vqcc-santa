# SPDX-License-Identifier: Apache-2.0
"""Exact ANF contraction and 64-bit dual-slice paired-plane decomposition."""
from core145 import *
import ctypes as C
import compile_table as d
from t_hyperplane import unpack_bits_35,pack_bits_35
lib=C.CDLL(str(W/'planes_j_145.dll'))
lib.solve.argtypes=[C.c_int]*3+[C.c_void_p,C.c_uint64,C.c_int]+[C.c_void_p]*3
lib.solve.restype=C.c_int
LSET={7:list(range(1,8)),12:[1,2,3,4,5,6,7,8,10,12,14,15],13:list(range(1,14)),15:list(range(1,16))}
def contract(delta,b):
    A,J=delta.shape
    M=1<<b
    H=(A+M-1)//M
    bits=unpack_bits_35(delta)
    hi=[pack(c) for c in bits[::M].T]
    mixed=bits^bits[np.arange(A)%M]^bits[(np.arange(A)//M)*M]^bits[0]
    idx,fan=d._gf2_col_basis(mixed)
    X=np.zeros((H*M,len(idx)),'u1')
    X[:A]=mixed[:,idx]
    X=X.reshape(H,M,len(idx))
    low=[pack(row^bits[0]) for row in bits[:M]]
    for bit in (1<<i for i in range(b)):
        for t in range(M):
            if t&bit:
                X[:,t]^=X[:,t^bit]
                low[t]^=low[t^bit]
    if A%M:X[-1,A%M:]=0
    active=[i for i in range(1,M) if low[i] or X[:,i].any()]
    return X,fan,hi,low,active

def planes(X,fan,labels,seed,allowed=None):
    H,M,m=X.shape
    l=len(labels)
    assert 2<=m<=64
    Y=X[1:,labels].reshape(H-1,l*m)
    phi=d._gf2_nullspace(Y)
    rng=np.random.default_rng(seed)
    if allowed is None:allowed=labels
    def tab(labels):
        a=np.array([0],'u2')
        for q in labels:
            a=np.concatenate((a,a^np.uint16(pack((np.arange(M)&q)==q))))
        return a
    vals=tab(labels)
    ok=np.zeros(65536,'u1')
    ok[tab(allowed)]=1
    best=0
    out=np.empty((m*l//2+1,3),'u8')
    goal=min(len(phi),m//2+(2 if l==7 else 4),60)
    # Use a fresh random subspace at each codimension. The kernel slice
    # changes synthesis choices only, never the truth table.
    for dt in range(goal,-1,-1):
        if (m*l-dt)%2:continue
        for tr in range(2 if l==7 and dt*2>=m+3 else 1):
            if dt:
                while True:
                    weights=rng.integers(0,2,(dt,len(phi)),'u1')
                    if len(d._span(pack(r) for r in weights))==dt: break
                rows=((weights@phi)&1).reshape(dt,l,m)
                packed=np.ascontiguousarray(rows.astype('u8')@(np.uint64(1)<<np.arange(m,dtype='u8')))
            else:packed=np.zeros(1,'u8')
            best=lib.solve(m,l,dt,packed.ctypes.data,seed*71+dt*13+1+tr,27000 if l==7 else 50000,vals.ctypes.data,ok.ctypes.data,out.ctypes.data)
            if best>0:break
        if best>0:break
    assert best>0
    sv,av,bv=out[:best].T
    sm=np.repeat(sv,2)
    ym=out[:best,1:].reshape(-1)
    a=((sm[None,:]>>np.arange(m,dtype='u8')[:,None])&1).astype('u1')
    b=((ym[None,:]>>np.arange(l,dtype='u8')[:,None])&1).astype('u1')
    B=(b[:,None,:]*a[None,:,:]).reshape(l*m,-1)
    G=d._gf2_solve_mat(B,Y.T)
    assert G is not None and np.array_equal((B@G)&1,Y.T)
    keys=[1<<k for k in labels]
    pairs=[(dot(s,fan),dot(y,keys),dot(z,keys),pack(G[2*i])<<1,pack(G[2*i+1])<<1)
            for i,(s,y,z) in enumerate(out[:best].tolist())]
    stats=dict(H=H,m=m,L=l,d_phi=len(phi),dt=dt,pairs=best,
               count_reference=math.ceil(l*(H-1)*m/(2*(H-1)+m+2*(l-1))),
               product_checked=True,B_sha256=guard.sha256_bytes(B.tobytes()),G_sha256=guard.sha256_bytes(G.tobytes()))
    return pairs,stats

def problem(x,y,b,seed,stages=None):
    A,J=x.shape
    before=x.copy()
    after=y.copy()
    for z in [before,after]:z^=(z&32)<<1
    X,fan,hi,low,active=contract(before^after,b)
    preserve={}
    for k in range(J):
        c=before[:,k]>>6
        if np.array_equal(c,after[:,k]>>6) and c.any():
            assert np.array_equal(c,c[(np.arange(A)>>b)<<b])
            preserve[17+7*k]=pack(c[::1<<b])
    if stages is None:stages=[active]
    assert sorted(sum(stages,[]))==active
    paired=[]
    logs=[]
    for i,labels in enumerate(stages):
        blocks=[(0,len(fan))] if len(fan)<=64 else [(0,32),(32,len(fan))]
        for left,right in blocks:
            ps,meta=planes(X[:,:,left:right],fan[left:right],labels,seed+i+left,active)
            paired+=ps
            logs.append(meta)
    for o,ma,mb,u,v in paired:
        for i in each(o):hi[i]^=u&v
        for i in each(ma):
            for j in each(mb):low[i|j]^=o
    assert all(not low[i] or i in active for i in range(len(low)))
    return len(X),hi,low,preserve,paired,logs,active


