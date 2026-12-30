# SPDX-License-Identifier: Apache-2.0
"""Compatibility of an overwrite by b low projections and 35-b high
numerator words. Support positions here are ordinary test data only.
Find equal native D,N-leading but unequal N on directed amplitude pairs."""
from active35 import *
CSRC=HERE35/'chair/rank35.cpp'
def build_rank():
    import os
    target=HERE35/'tmp'
    os.environ['TMP']=os.environ['TEMP']=os.environ['TMPDIR']=str(target)
    dll=target/('rank35_'+digest(CSRC)[:16]+'.dll')
    subprocess.run(['g++','-std=c++17','-O3','-Wall','-Wextra','-Werror','-shared',
             '-static-libgcc','-static-libstdc++','-Wl,--no-insert-timestamp',str(CSRC),'-o',str(dll)],
             cwd=target,check=True)
    ref=ctypes.CDLL(str(dll));fn=ref.rank35
    fn.argtypes=[ctypes.c_uint]*3+[ctypes.c_void_p]*6;fn.restype=ctypes.c_int
    return fn
def census(fn,src,mat,b):
    weights=np.ascontiguousarray(src.T,dtype=F.Z)
    n,k=weights.shape
    out=zeros(n,2)
    arr=[weights,mat,F.LOG,F.EXP,F.INV,out]
    assert mat.shape==(35,4096)
    assert all(x.dtype==np.uint16 and x.flags.c_contiguous for x in arr)
    assert fn(n,k,b,*(x.ctypes.data for x in arr))==0
    return out
def public(r):
    x=np.arange(4096,dtype=F.Z)
    out={}
    a=zeros(32,4096);p=frob(x,7)
    for i in reversed(range(32)):
        a[i]=eval_poly(r[128*i:128*i+128],x)
        if i!=31:a[i]^=mul(p,a[i+1])
    mon=np.ones((31,4096),F.Z)
    for k in range(1,len(mon)):mon[k]=mul(x,mon[k-1])
    for t in (7,8,9,10):
        b=(L-1)//(1<<t)+1
        out[b]=np.vstack([a[::1<<(t-7)],mon[:35-b]])
    return out
def null(mat):
    a=mat.copy();i=0;cols=[]
    for j in range(a.shape[1]):
        p=np.flatnonzero(a[i:,j])
        if not len(p):continue
        row=i+int(p[0]);a[[i,row]]=a[[row,i]]
        a[i]=mul(a[i],iv[a[i,j]]);u=a[:,j].copy();u[i]=0
        a^=mul(u[:,None],a[i,None,:]);cols.append(j);i+=1
    assert len(cols)==a.shape[1]-1
    v=zeros(a.shape[1],1)
    j=next(z for z in range(len(v)) if z not in cols)
    v[j]=1;v[cols,0]=a[:len(cols),j]
    assert not F.lin(mat,v).any()
    return v[:,0]
def vec(x):return list(map(int,x))
def witness(mat,b,wu,r):
    rng=np.random.default_rng(7635580+b)
    for attempt in range(32):
        top=rng.choice(4095,34,replace=False)+1
        if rank(mat[:,top])!=34:continue
        row=null(mat[:,top].T)
        y=np.bitwise_xor.reduce(mul(row[:,None],mat),axis=0)
        y[top]=1;y[0]=1;new=np.flatnonzero(y==0)
        if not len(new):continue
        for last in new[:2]:
            roots=np.append(top,last).astype(F.Z)
            A=mat[:,roots];v=null(A)
            assert rank(A)==34
            diff=mul(v,iv[wu[roots]])
            # Vary amplitudes along the one-dimensional kernel.
            anchor=rng.integers(1,4096,(35,1),dtype=F.Z)
            e=anchor^mul(diff[:,None],np.arange(512,dtype=F.Z)[None,:])
            e=e[:,(e!=0).all(axis=0)]
            X=np.broadcast_to(roots[:,None],e.shape)
            raw=P.moments_batch(X,e)
            errors,d,n,_,_=P.run_76_batch(raw.T.astype(np.int32))
            groups={}
            for i,err in enumerate(errors):
                if err:continue
                key=int(d[-1,i])
                if key not in groups:groups[key]=i;continue
                ids=[groups[key],i]
                D=d[:,ids].astype(F.Z);N=n[:,ids].astype(F.Z)
                eq(D[:,0],D[:,1]);assert np.any(N[:,0]!=N[:,1])
                eq(N[b:,0],N[b:,1])
                X=X[:,ids];E=e[:,ids]
                dz,nz=rational(X,mul(wu[X],E))
                eq(D,mul(dz,D[-1]));eq(N,mul(nz,D[-1]))
                power=7+(32//b).bit_length()-1
                q=active_pair(D,N,r,power)
                eq(q[:,0],q[:,1])
                T=F.lin(A,mul(wu[X],E));eq(T[:,0],T[:,1])
                eq(q,projected(np.vstack([D,N]).T,np.repeat(T[:b],32//b,axis=0).T,power))
                assert np.any(raw[ids[0]]!=raw[ids[1]])
                return dict(b=b,attempt=attempt,free_columns=1,rank=34,roots=vec(roots),
                     amplitudes=[vec(a) for a in E.T],D=vec(D[:,0]),N=[vec(a) for a in N.T],
                     common_Z=vec(q[:,0]),matching_N_leading=35-b,distinct_input=True,
                     same_native_D=True,all_amplitudes_nonzero=True,
                     identical_spectators_claim=False)
    raise AssertionError(('not found',b))
def main(quick):
    fn=build_rank()
    mask,lam,mu,wu=masks();p,r=opened(mask)
    mats=public(r);totals={b:Counter() for b in mats};cases=[]
    for b,v in mats.items():
        w=witness(v,b,wu,r);cases.append(w)
        print('VERIFIED collision',b,w['rank'],w['attempt'],w['D'][-1],flush=True)
    for pos,k,X,E,S in arrays(quick):
        for b,v in mats.items():
            ranks=census(fn,X,v,b)
            for i in range(min(2,len(ranks))):
                assert rank(v[:b,X[:,i]])==ranks[i,0] and rank(v[:,X[:,i]])==ranks[i,1]
            miss=np.flatnonzero(ranks[:,1]!=k)
            for i in miss:assert rank(v[:,X[:,i]])==ranks[i,1]
            a=totals[b]
            a['rows']+=len(ranks)
            a['projection_below_generic']+=int((ranks[:,0]<min(k,b)).sum())
            a['completion_loss']+=len(miss)
            a['lost_bits']+=12*int((k-ranks[:,1]).sum())
    record={str(b):a for b,a in totals.items()}
    print('VERIFIED completion test',record,flush=True)
    result('completion',dict(weighted=record,collision=cases,program_sha=digest(CSRC),corrected_sha=sha(r)),
        dict(scope='Specific map on D,N preserving D and leading N exactly and overwriting the remaining slots by Z. No claim that auxiliary flags, other completions or phase-only circuits collide.'))
if __name__=='__main__':main('--fast' in sys.argv)
