# SPDX-License-Identifier: Apache-2.0
"""Specialize the known H1 two-link codes while keeping the other link exact."""
import os,sys,ctypes as ct
os.environ['SEARCH144']=os.environ['CPU_SEARCH144']='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
from bank98 import *
from transition import labels
from fit144 import measure
from engine144 import context
from codes import parity
from pathlib import Path
import bank_solver82 as bk
from scipy.linalg import block_diag
from numpy import bitwise_xor as xor
raw,inputs=context()
z=dict(np.load('compiled/H1fit/submission.npz'))
q,w,e=z['angle_words'],z['W'],z['tree_edges']
o=z['H2_I']-w.sum(1)
raw.e=e
n=len(q); rows=np.arange(n)
spec=json.loads(Path('partition.json').read_text())
verify_partition(q,spec)
lib=ct.CDLL(str(HERE/'mask149.dll'))
i,p=ct.c_int,ct.c_void_p
lib.close149.argtypes=[i,i,p,p,p,p,i,i,i];lib.close149.restype=ct.c_double
lib.neighbors149.argtypes=[i,i,p,p,i,p,p];lib.neighbors149.restype=None
def costs(q,w,o):
    u,y,res,g,h=derivatives(raw,q[76:],w,e)
    G,H=prices1(q[:76],raw.base-unpack(o.ravel()@y),e)
    return np.vstack([.16*G,g]),np.vstack([.16*H,h])
g,h=costs(q,w,o)
def spread(P):
    words=P.astype('u4')@(np.uint32(1)<<np.arange(30,dtype='u4'))
    out=np.zeros(1<<len(words),'u4')
    for j,m in enumerate(words):
        b=1<<j;out[b:b+b]=out[:b]^m
    return out
def metrics(qc,name,detail):
    key=HERE/'exports'/f'{name}.npz'
    store(raw,qc,w,o,key)
    v=measure(raw,qc,w,o)
    print(name,v['error_1']*1e3,v['error_2']*1e3,detail,peak_rss(),flush=True)
    savejson(key.with_suffix('.json'),dict(name=name,estimate=v,extra=detail,hash=digest(key),peak_rss=peak_rss()))
def specialize(q,k,width,depth,seed):
    ch=spec[0 if k<=5 else 1]
    b=ch['start']
    s=slice(5*b,5*(b+3))
    row=q[:,s].reshape(n,3,5)
    right=np.arange(3)>=k-b
    perm=right if right.sum()==1 else ~right
    d=bk.pack5(row[:,k-b]^row[:,k-b-1])
    target=bk.unpack5(d)
    m=np.asarray(ch['P'],'u2').ravel()
    checks=(((m[None]>>np.arange(10)[:,None])&1)).astype('u1')
    rng=np.random.default_rng(seed)
    P=bk.null(checks)
    basis=np.eye(20,dtype='u1')
    for j in range(120):
        x,y=rng.choice(20,2,replace=False);basis[x]^=basis[y]
    P=(basis@P)&1
    assert len(bk.null(P.T))==0
    code=spread(P)
    old=bk.signed(row)
    cost=np.zeros((n,5,64),'f4')
    sol=np.zeros((n,5,64),'u1')
    a=np.arange(64,dtype='u1')
    for lane in range(5):
        orig=old[:,:,lane,None]
        step=bk.signed((orig&63)^a)-orig
        gg=g[:,s].reshape(n,3,5)[:,:,lane,None]
        hh=h[:,s].reshape(n,3,5)[:,:,lane,None]
        C=np.maximum(gg*step+hh*step**2,.12*hh*step**2)
        left=C[:,~perm].sum(1);rightcost=C[:,perm].sum(1)
        for j in range(64):
            v=left+rightcost[:,a^j]
            t=v.argmin(1)
            sol[:,lane,j]=t
            cost[:,lane,j]=v[rows,t]
    alter=np.zeros(n,'u4')
    if width<20:
        # Extend the parity-check matrix by dual coordinates of this kernel basis.

        def dual(P):
            x=np.c_[P.copy(),np.eye(len(P),dtype='u1')]
            cols=[]
            for j in range(30):
                i=len(cols);pick=np.flatnonzero(x[i:,j])
                if not len(pick):continue
                t=i+pick[0];x[[i,t]]=x[[t,i]]
                hits=x[:,j].astype(bool);hits[i]=False;x[hits]^=x[i];cols.append(j)
            M=np.zeros((30,len(P)),'u1');M[cols]=x[:,30:]
            assert np.array_equal((P@M)&1,np.eye(20))
            return M
        size=1<<(20-width);R=dual(P)[:,:20-width]
        tagmap=(R.astype('u2')@(1<<np.arange(20-width))).reshape(5,6)
        order=parity(target,tagmap)
        C=np.empty((n,size),'f4');moves=np.empty((n,size),'u4')
        lib.neighbors149(n,len(code),ptr(code),ptr(cost),size,ptr(C),ptr(moves))
        prices=C[rows[:,None],order[:,None]^np.arange(size)]
        choices=[]
        for _ in range(30):
            T=labels(prices,rng.integers(size,size=16),7)
            choices.append((prices[rows,T].sum(),T))
        T=min(choices,key=lambda a:a[0])[1]
        alter=moves[rows,T^order].copy()
        code=code[::size].copy()
    if width==22:
        P=bk.null(checks[:8]);code=spread(P)
    if depth<15:

        blocks=n//16
        for offset in range(15-depth):
            z0=xor.reduce((d^alter)[:blocks*16].reshape(-1,16)[:,offset::15-depth],axis=1)
            # Force the common low term to zero. Cancel the syndrome at a
            # fixed low address across all legal banks before kernel repair.
            import soft144
            from codes import lookup
            H=bk.null(np.array([((code[1<<i]>>np.arange(30))&1) for i in range(width)],dtype='u1'))
            T=(H.T.astype('u2')@(1<<np.arange(len(H)))).reshape(5,6)
            syn=parity(bk.unpack5(z0),T)
            assert np.all(syn==syn[0])
            if syn[0]:
                choices=[]
                for lo in range(offset,16,15-depth):
                    sel=np.arange(lo,n,16)
                    init=bk.unpack5(alter[sel])
                    cs=np.ascontiguousarray(cost[sel[:,None,None],np.arange(5)[None,:,None],init[:,:,None]^a])
                    val,action=soft144.five(cs,lookup(T),len(H),True)
                    choices.append((float(val[:,syn[0]].sum()),lo,action[:,syn[0]].copy()))
                _,lo,add=min(choices,key=lambda z:z[0])
                alter[lo::16]^=add
            tt=np.ascontiguousarray(xor.reduce((d^alter)[:blocks*16].reshape(-1,16)[:,offset::15-depth],axis=1))
            assert np.isin(tt,code).all()
            init=bk.unpack5(alter)
            c=np.ascontiguousarray(cost[rows[:,None,None],np.arange(5)[None,:,None],init[:,:,None]^a])
            out=np.zeros(n,'u4')
            lib.close149(n,len(code),ptr(code),ptr(tt),ptr(c),ptr(out),blocks,offset,15-depth)
            alter^=out
    change=bk.unpack5(alter)
    l=sol[rows[:,None],np.arange(5),change]
    msk=l[:,None,:]^(change[:,None,:]*perm[None,:,None])
    result=q.copy()
    result[:,s]=bk.physical(row^msk,row).reshape(n,-1)
    assert np.array_equal(bk.pack5(result[:,5*k-5:5*k]^result[:,5*k:5*k+5]),d^alter)
    # Exact rank and active ANF support on the 92 complete banks plus final singleton.
    dd=d^alter
    mix=dd^dd[rows%16]^dd[rows//16*16]^dd[0]
    rank=30-len(bk.null(((mix[:,None]>>np.arange(30))&1).astype('u1')))
    anf=dd[:-1].reshape(-1,16).copy()
    for b0 in (1,2,4,8):
        f=np.arange(16);ix=(f&b0)!=0;anf[:,ix]^=anf[:,f[ix]^b0]
    active=(1+np.flatnonzero(np.any(anf[:,1:],axis=0))).tolist()
    assert len(active)<=depth and rank<=width,(active,rank)
    return result,dict(k=k,m=rank,L=len(active),active=active,seed=seed,changed=int((alter!=0).sum()),proxy=float(cost[rows[:,None],np.arange(5),change].sum()*4e6*STEP**2))
if __name__=='__main__':
    for opt in sys.argv[1:]:
        width,depth,seed,*ids=map(int,opt.split('_'))
        qc=q.copy();meta=[]
        for k in ids:
            qc,detail=specialize(qc,k,width,depth,seed+k)
            meta.append(detail)
            metrics(qc,'strict'+opt+'_b'+str(k),meta)


