# SPDX-License-Identifier: Apache-2.0
"""Nested 3-bit per lane code. Screen on diagonal stiffness samples from continuous rays."""
from working_set import limit_rss
limit_rss(1040)
import numpy as np
from pathlib import Path
import itertools,json
from locks94 import order,rref,rank_profile,design
from leaders import _span
import states
HERE=Path(__file__).parent
def mul(x,y):
    r=0
    for i in range(3):
        if (y>>i)&1:r^=x
        x<<=1
        if x&8:x^=11
    return r
def book(rows):
    a=np.zeros((1<<len(rows),5),dtype='u1')
    for i,v in enumerate(rows):
        a[1<<i:2<<i]=a[:1<<i]^v
    return a
def family(rng):
    # A random basis of GF(8) per lane. Evaluating a polynomial of degree
    # <= 1 on five distinct field elements gives full two-lane projection.
    coords=rng.choice(8,5,replace=False)
    A=[]
    for j in range(5):
        while True:
            x=rng.choice(np.arange(1,8),3,replace=False)
            if x[0]^x[1]!=x[2]:break
        A.append([int(np.bitwise_xor.reduce(x,where=((i>>np.arange(3))&1)==1,initial=0)) for i in range(8)])
    rows=[]
    for p in range(5):
        for c in (1,2,4):
            zz=[]
            for j,a in enumerate(coords):
                t=c
                for _ in range(p):t=mul(t,int(a))
                zz.append(A[j][t])
            rows.append(zz)
    return np.array(rows,dtype='u1')
def check_rows(G):
    v=[sum(int(z)<<(6*j) for j,z in enumerate(row)) for row in G]
    assert len(_span(v))==15
    a=np.array([[(z>>(6*(j//3)+j%3))&1 for j in range(15)] for z in v],dtype='u1')
    aug=np.hstack([a,np.eye(15,dtype='u1')])
    for j in range(15):
        k=j+np.flatnonzero(aug[j:,j])[0];aug[[j,k]]=aug[[k,j]]
        mask=aug[:,j].astype(bool);mask[j]=False
        aug[mask]^=aug[j]
    assert np.array_equal(aug[:,:15],np.eye(15))
    C=[]
    for h in aug[:,15:].T[::-1]:
        m=sum(int(b)<<(6*(j//3)+j%3) for j,b in enumerate(h))
        for j,s in C:
            if m>>j&1:m^=s
        C.append(((m&-m).bit_length()-1,m))
    for k,(j,s) in enumerate(C):
        assert all((s&w).bit_count()%2==0 for w in v[:14-k])
    return C
def kernel(C):
    rows=dict(rref(C))
    return np.asarray([[((w+sum(((s&w).bit_count()&1)<<j for j,s in rows.items()))>>(6*l))&7 for l in range(5)]
        for w in (1<<j for j in range(30) if j%6<3 and j not in rows)],dtype='u1')
def samples(seed,n):
    from physics import splitmass
    src=HERE.parent/'chem_astra_v7apex_rtx5050_allgreen/runs/D/probe/refined'
    assert states.digest(src/'state.json')=='9ca77d979d41050450ddfac165c171f584a37fb060d24f16ae5afcc7e5dc9ad4'
    z=states.read(src);u,w,e,tie=(z[k] for k in ('u','w','edges','tie'))
    e=e[order(u,w,e,12)]
    a=u[tie];g=w.transpose(0,2,1)@((a@a.transpose(0,2,1))**2)@w
    mass=np.maximum(0,(w@g*w).sum(-1)).ravel()
    h=mass[:,None]*(u*u@splitmass(e).T)
    h=h[:,10:].reshape(-1,5)
    # Continuous local losses are capped to reduce domination by one cell.
    h=h/(1+(h/6.5e-9)**.385)
    rng=np.random.default_rng(seed)
    w=h[rng.choice(len(h),n,p=h.sum(1)/h.sum())]
    w=w/w.sum(1,keepdims=True)
    targets=rng.uniform(0,8,(n,5))
    d=((targets[:,:,None]-np.arange(8)+4)%8-4)**2
    return (w[:,:,None]*d).astype('f4').transpose(1,2,0).copy()
def score(G,D):
    B=book(G)
    a=sum(D[j,b] for j,b in enumerate(B.T))
    return float(a.min(0).mean())
def screen():
    rng=np.random.default_rng(9542)
    d=samples(955,1024);s=samples(956,8192)
    rows=[]
    for i in range(400):
        g=family(rng)
        rows.append((score(g[:7],d)+.5*score(g[:9],d),i,g))
    best=None
    for c,i,g in sorted(rows)[:16]:
        sc=[score(g[:15-r],s) for r in (6,7,8,9,10)]
        key=sc[2]+.45*sc[0]+.1*sc[4]
        if best is None or key<best[0]:best=key,i,sc,g
    key,i,sc,g=best
    C=check_rows(g)[:10]
    assert all(min(rank_profile(C[:r])[1])==6 for r in [6,7,8,9])
    ref=[score(kernel(design(r,2041)),s) for r in (6,7,8,9,10)]
    out=dict(index=i,seed=9542,checks=C,rank_profile={r:rank_profile(C[:r]) for r in (6,7,8,9,10)},
        screened=400,reference=ref,selected=sc,metric='Normalized weighted squared distance on simulated uniform residues with sampled continuous stiffness')
    print(out)
    (HERE/'codes95.json').write_text(json.dumps(out,indent=2)+'\n')
def chosen(r):
    return [tuple(x) for x in json.loads((HERE/'codes95.json').read_text())['checks'][:r]]
if __name__=='__main__':screen()
