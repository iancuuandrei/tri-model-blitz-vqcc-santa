#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Derive a small integer left inverse on a set of legal observable rows.
It bounds the distance of each angle from its original value, modulo 1 turn.
"""
from angle_certificate import *
FILE=ROOT/'analysis/unwrap.json'
M=1<<61  # One T step. Direct T and Clifford phases disappear in this quotient.
def find(xs,A,tol,trial=0):
    # Pick a 33 by 33 minor by a sequence of unit pivots.
    a=A.T.astype(np.int64)
    n,m=a.shape
    weight=(tol.astype(float)/1e9)
    cols=[]
    src=[]
    rng=np.random.default_rng(515+trial)
    for k in range(m):
        avail=np.abs(a)==1
        ids=np.flatnonzero(avail.any(axis=1))
        if not len(ids):return None
        magnitude=np.abs(a).sum(axis=1)
        cost=magnitude*(1.+0.08*np.log1p(weight))
        if trial:cost*=rng.uniform(0.82,1.18,n)
        ix=int(ids[np.argmin(cost[ids])])
        cand=np.flatnonzero(avail[ix])
        freq=np.abs(a[:,cand]).sum(axis=0).astype(float)
        j=int(cand[np.argmin(freq)])
        sign=int(a[ix,j])
        cols.append(j)
        src.append(int(xs[ix]))
        pivot=a[ix].copy()*sign
        f=a[:,j].copy()
        a-=f[:,None]*pivot
        weight+=np.abs(f)*weight[ix]
        a[ix]=0
    # Invert with integer operations only. The forward pivots were units.
    mat=[[int(A[k,np.searchsorted(xs,x)]) for k in cols]+[int(i==j) for j in range(m)] for i,x in enumerate(src)]
    for k in range(m):
        if abs(mat[k][k])!=1:return None
        mat[k]=[mat[k][k]*v for v in mat[k]]
        for j in range(m):
            if k!=j and mat[j][k]:
                mat[j]=[x-mat[j][k]*y for x,y in zip(mat[j],mat[k])]
    inv=[mat[cols.index(k)][m:] for k in range(m)]
    return dict(observations=src,inverse=inv)
def certify(cert):
    xs=cert['observations']
    b=cert['inverse']
    q,e,t,u,_=matrix(np.array(xs,dtype=np.int64))
    if cert.get('free_bias'):
        q=np.vstack((q,np.ones(len(xs),np.int8)))
    n=len(q)
    check(len(xs)==n and len(b)==n and len(set(xs))==n and all(1<=x<=N for x in xs),'bad minor')
    check(all(abs(int(z))<=int(y) for z,y in zip(e,t)),'invalid anchor')
    for j,w in enumerate(b):
        check(len(w)==n and all(type(v)==int for v in w),'non-integral inverse')
        for k,r in enumerate(q):
            check(sum(int(v)*c for v,c in zip(r,w))==int(j==k),'inverse identity failed')
    bound=[sum(abs(c)*(int(y)+abs(int(z))) for c,y,z in zip(w,t,e)) for w in b]
    return dict(modulus=M,coordinate_bounds=bound,sum_bounds=sum(bound),twice_max_tolerance=1<<41,
                unique_unwrap=(sum(bound)+(1<<41)<M//2),max_absolute_coefficient=max(abs(v) for row in b for v in row))
def build(free_bias=False,path=FILE):
    xs=np.unique(np.r_[np.arange(1,1024),np.linspace(1024,N,8192,dtype=np.int64),
                       np.random.default_rng(85).integers(1,N+1,6144)])
    A,e,t,u,idx=matrix(xs)
    if free_bias:A=np.vstack((A,np.ones(len(xs),np.int8)))
    best=None
    for trial in range(16):
        cert=find(xs,A,t,trial)
        if cert is None:
            print('no unit minor',trial,flush=True)
            continue
        cert['free_bias']=free_bias
        v=certify(cert)
        print('trial',trial,v['sum_bounds'],v['unique_unwrap'],flush=True)
        if best is None or v['sum_bounds']<best['sum_bounds']:
            best=dict(circuit=sha(SOURCE),**cert,**v)
        if best['unique_unwrap']:break
    check(best and best['unique_unwrap'],'no sufficient small inverse')
    path.write_text(json.dumps(best,indent=1)+'\n')
def verify(path=FILE):
    d=json.loads(path.read_text())
    check(d['circuit']==sha(SOURCE),'basis mismatch')
    r=certify(d)
    check(r['unique_unwrap'] and all(r[k]==d[k] for k in r),'no unique unwrap')
    print('Integer inverse verified',r['sum_bounds'],'plus',r['twice_max_tolerance'],'<',M//2)
if __name__=='__main__':
    if '--build' in sys.argv:build()
    verify()
