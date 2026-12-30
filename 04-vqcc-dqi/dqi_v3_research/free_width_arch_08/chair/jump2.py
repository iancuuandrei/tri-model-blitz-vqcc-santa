# SPDX-License-Identifier: Apache-2.0
"""A two-step Hankel update with det z^4 and no division by E0.
This is a full-residual word experiment. No physical cost attributed.
"""
from local8 import *
from involution import emit,recover,end
from functools import reduce
from operator import xor
def series(a,b,n):
    x=blank(n,a.shape[1])
    for i in range(min(n,len(a))):
        length=min(len(b),n-i)
        x[i:i+length]^=mul(a[i],b[:length])
    return x
def plus_shift(x,y,h):
    z=x.copy()
    z[h:h+len(y)]^=y
    return z
def delta(a,b,e):
    gamma=series(a,e,4)
    if len(b):
        gamma[2:]^=series(gamma,series(b,e,2),2)
    return gamma,sq(gamma[1])^mul(gamma[0],gamma[2])
def forward(a,b,e):
    # Input q,m in the denominator form (a,b), all remaining e.
    n=len(e);assert n>=4
    (r,s,t,u),den=delta(a,b,e)
    assert den.all() and a[0].all()
    scale=sq(mul(a[0],I[den]))
    H=mul(np.stack((den,mul(s,t)^mul(r,u),sq(t)^mul(s,u))),scale)
    g=mul(np.stack((r,s)),sq(I[a[0]]))
    L=series(H,np.stack((r,s)),2)
    Q=prod(a,g)
    if len(b):Q[2:]^=mul(b,sq(e[0]))
    D=prod(a,H)
    if len(b):D[2:]^=prod(b,L)
    eq(Q[:2],e[:2])
    eq(L,series(Q,D,2))
    chk=mul(H,sq(e[0]))^prod(L,g)
    assert (chk[2]==1).all() and not chk[:2].any()
    v=series(D,e,n);v[:2]^=L
    assert not v[:4].any()
    return D,Q,ag.solve(v[4:],a,n-4)
def A0(d,q):
    return mul(sq(q[0]),d[2])^mul(sq(q[1]),d[0])^mul(q[0],mul(q[1],d[1])^mul(q[2],d[0]))
def inverse(d,q,v):
    # L is available before either row is altered.
    r=series(d,q,4);L=r[:2]
    p=mul(d,sq(q[0]))^prod(L,q)
    assert not p[:2].any()
    a=p[2:]
    assert a[0].all()
    eq(a[0],A0(d,q))
    scale=sq(I[a[0]])
    g=mul(series(a,q,2),scale)
    top=sq(mul(q[0],d[2])^mul(q[2],d[0]))^mul(L[1],r[3])
    H=mul(np.vstack((series(a,d,2),top)),scale)
    w=prod(g,d)^prod(H,q)
    assert not w[:4].any()
    b=w[4:]
    y=blank(len(v)+4,d.shape[1])
    y[:2]=L
    if len(v):y[4:]=series(a,v,len(v))
    e=ag.solve(y,d,len(y))
    eq(e[:2],q[:2])
    return a,b,e
def move(z,degree,lo,hi,back,stats):
    # Same reference as path35.advance, while retaining every residual word.
    if back:
        for i in range(hi,lo,-1):
            ids=np.flatnonzero(degree==i)
            if not len(ids):continue
            a,b,e=ag.decode(z[:,ids],i)
            for k,sub in groups(first(b)):
                h=k+1
                assert h<=i
                ix=ids[sub]
                z[:,ix]=ag.encode(*ag.backward(a[:,sub],b[:,sub],e[:,sub],h))
                degree[ix]=i-h
        return
    for i in range(hi):
        ids=np.flatnonzero(degree==i)
        if not len(ids):continue
        a,b,e=ag.decode(z[:,ids],i)
        for k,sub in groups(first(e[:hi-i])):
            h=k+1
            if i+h>hi:continue
            assert i+h>lo
            ix=ids[sub]
            z[:,ix]=ag.encode(*ag.forward(a[:,sub],b[:,sub],e[:,sub],h))
            degree[ix]=i+h
            stats['jump_'+str(h)]+=len(ix)
def two(z,degree,k,back,stats):
    s=degree==(k+2 if back else k)
    ids=np.flatnonzero(s)
    take=np.zeros(len(degree),bool)
    if not back:stats['incomplete_cut']+=pop(~s)
    if len(ids):
        a,b,e=ag.decode(z[:,ids],k+2 if back else k)
        determinant=A0(a,b) if back else delta(a,b,e)[1]
        keep=determinant!=0
        take[ids[keep]]=True
        if not back:
            stats['denominator_zero']+=pop(~keep)
            stats['nonzero_e0_singular_block']+=pop((e[0]!=0)&~keep)
            stats['full_cut']+=pop(s)
        if keep.any():
            ix=ids[keep]
            a,b,e=a[:,keep],b[:,keep],e[:,keep]
            x,y,w=(inverse if back else forward)(a,b,e)
            if not back:
                # Compare with an independent ordinary or jump path, up to scale.
                jump=e[0]==0
                stats['block_jump_2']+=pop(jump)
                stats['block_regular']+=pop(~jump)
                stats['jump_2']+=pop(jump)
                stats['jump_1']+=2*pop(~jump)
                for flag,mask in groups(jump):
                    d,q,t=ag.forward(a[:,mask],b[:,mask],e[:,mask],2 if flag else 1)
                    if not flag:d,q,t=ag.forward(d,q,t,1)
                    f=mul(x[0,mask],I[d[0]])
                    assert f.all()
                    eq(mul(d,f),x[:,mask]);eq(q,mul(y[:,mask],f));eq(mul(t,f),w[:,mask])
                    eq(f,mul(a[0,mask],I[e[1,mask]]) if flag else sq(I[e[0,mask]]))
                eq(A0(x,y),a[0])
            z[:,ix]=ag.encode(x,y,w)
            degree[ix]=k if back else k+2
    if not take.all():
        rest=z[:,~take];le=degree[~take]
        move(rest,le,k,k+2,back,stats)
        z[:,~take]=rest;degree[~take]=le
    return take
def stress_cases():
    # m=3, X=E0=0, E1 runs over every nonzero scalar. Also force delta=0 with E0 nonzero.
    q=4095
    rng=np.random.default_rng(99843)
    a=rng.integers(0,4096,(4,q),dtype=np.int32);a[0]=np.arange(1,q+1)
    b=rng.integers(0,4096,(3,q),dtype=np.int32)
    e=rng.integers(0,4096,(12,q),dtype=np.int32);e[0]=0;e[1]=np.arange(q,0,-1)
    for u,v in zip(inverse(*forward(a,b,e)),(a,b,e)):eq(u,v)
    e[0]=np.arange(1,q+1)
    de=delta(a,b,e)[1]
    e[2]^=mul(de,I[mul(sq(a[0]),e[0])])
    assert not delta(a,b,e)[1].any()
    return dict(forced_jump=q,forced_singular=q)
def main():
    check7()
    fast='--fast' in sys.argv
    cohorts={}
    for name in ('historical','directed','weighted'):
        src=data6()[COHORTS[name]]
        if fast and name=='weighted':src=src[-1000:]
        stats=collections.Counter()
        h=Hs('pk','normalized_D','raw_S','D_K')
        for pos,u in pieces(src,4096):
            s=u[:70]
            z=np.vstack((homogeneous(s.shape[1]),s))
            lev=np.zeros(s.shape[1],np.int32)
            move(z,lev,0,9,False,stats)
            check={}
            for k in range(9,35,2):
                check[k]=sha(two(z,lev,k,False,stats))
            terminal=emit(z)
            d=mul(terminal[:36],I[terminal[35]])
            pk=stress.divide(prod(end.P2,terminal[36:]),d)[1]
            y=recover(terminal)
            level=degree_code(y[1:]);eq(level,lev);eq(y,z)
            for k in range(33,8,-2):
                assert sha(two(y,level,k,True,stats))==check[k]
            move(y,level,0,9,True,stats)
            eq(y[1:],s);assert not level.any() and (y[0]==1).all()
            for f,x in zip(h.values(),(pk,d,y[1:],terminal)):f.update(canonical_bytes(x))
        hashes=hexes(h)
        if not fast:
            ref=rec7('chain')['VERIFIED']['cohorts'][name]
            assert hashes['pk']==ref['hashes']['pk']
            for key,v in ref['statistics'].items():
                if key.startswith('jump_'):assert v==stats[key],(key,v,stats[key])
            assert stats['block_jump_2']+stats['block_regular']+stats['denominator_zero']+stats['incomplete_cut']==13*len(src)
        cohorts[name]=dict(rows=len(src),stats=dict(stats),hashes=hashes,failed=0)
        print('VERIFIED',name,len(src),stats,flush=True)
    tests=stress_cases()
    if not fast:
        done8('jump2',dict(cohorts=cohorts,stress=tests,
              scope='Full residual reference. Bidirectional pair includes jump of two and keeps all 71 logical words.'),
              dict(gate_T=None,HMR=None,full_Q=None,net_saving=None,new_score=None,build=False))
if __name__=='__main__':main()
