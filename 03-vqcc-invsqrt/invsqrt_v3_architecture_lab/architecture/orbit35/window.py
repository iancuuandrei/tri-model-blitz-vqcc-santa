# SPDX-License-Identifier: Apache-2.0
"""Lift using a shared increment stable across low-word updates."""
from bridge import *
from assemble import build as assemble
from math import ceil
def same(v):
    a,d=np.unique(v,return_counts=True)
    return list(zip(a.tolist(),d.tolist()))
def controlled_add(c,flag,x,aux,minus=False):
    if minus:c.flip(x)
    inc(c,x,flag,aux)
    if minus:c.flip(x)

def step(c,xs,tab,tgt,aux,minus=False,fn=bitfun):
    if not np.any(tab>0):return
    if len(tgt)==1:return fn(c,xs,tgt[0],tab,aux)
    q=c.alloc()[0];start=len(c.ops)
    fn(c,xs,q,tab,aux)
    ops=c.ops[start:]
    controlled_add(c,q,tgt,aux,minus)
    # Keep one reconstruction for the return. The function can be
    # evaluated on the adjusted word as well as the original word.
    mark=len(c.ops);m=c.hmr(q)
    def recover():
        c.ops.extend(ops);c.z(q,m)
    c.install(mark,recover)
    c.free_([q])
def folded(c,T,n):
    for w in T[-n-1:-1]:c.cx(T[-1],w)
    return T[-n-1:-1]
@lru_cache(None)
def controls():
    p=values();t=p>>6;h=((p&63)+delta(t))>>6
    items=np.unique((t<<7)+h);t=items>>7;h=items&127
    seq=[]
    x=t+(h&3)
    for j in (2,3,4,5,6):
        y=x+(h&(1<<j))
        for n in range(1,10):
            keys=np.r_[x,y];a=(keys^(keys>>13))>>(13-n)
            key=4*a+np.tile(h&3,2)
            v=np.tile((h>>j)&1,2)
            tab=np.full(4<<n,-1,np.int32);tab[key]=v
            if np.array_equal(tab[key],v):break
        else:raise ValueError(j)
        seq.append((j,n,tab))
        x=y
    assert np.array_equal(x,t+h)
    return seq
def high2(c,T,L,carry,aux,fn=bitfun):
    c.tag('LIFT')
    c0,c1=carry
    # Add the two known low bits to T, correcting the auxiliary addend.
    src=carry+aux+L[:2]
    core.plus(c,src,T[:13])
    c.flip(T[2:13]);core.plus(c,src[2:],T[2:13]);c.flip(T[2:13])
    for j,n,tab in controls():
        # The folded local digit must be restored before updating T.
        def oracle(c,x,q,tab,aux):
            folded(c,T,n)
            fn(c,x,q,tab,aux)
            folded(c,T,n)
        step(c,carry+T[-n-1:-1],tab,T[j:13],aux+L,fn=oracle)
    c.tag('RECOVER')
    nextbit=tables()[2]
    c.erase_later(c1,lambda:fn(c,[L[5]]+T+[c0],c1,nextbit,aux+L[:5],priority=list(range(14,7,-1))+[15]))
    c.cx(T[0],c0)
    return [c0]+L+T
def make(lowfn=low,highfn=high2):
    c=core.Tape(35);c.reclaim(range(22,29))
    p=list(range(20));aux=list(range(20,29))
    L,carry=lowfn(c,p,aux)
    cut=len(c.ops)
    U=highfn(c,p[6:],L,carry,aux)
    assert len(c.free)==5 and len(U)==21 and c.peak==35
    return c,U,cut,L,carry
def validate(mid,n=6400):
    c,U,cut,L,carry=mid
    rev=c.rev(c.ops);p=values()
    if n:p=np.r_[p[:120],p[-120:],p[::max(1,len(p)//n)]]
    for start in range(0,len(p),32768):
        v=p[start:start+32768]
        s=K.Sim(len(v),35,seed=start+591)
        s.set_word(range(20),v);s.set_word(range(20,29),(v*31+1)&511)
        prev=s.q.copy();s.run(c.ops,stop=cut)
        u=transform(v)
        seen=s.get_word(L+carry)
        ix=np.flatnonzero(seen!=(((v&63)+delta(v>>6))&((1<<(len(carry)+6))-1)))[:5]
        if len(ix):raise ValueError(('low',v[ix],seen[ix],((v&63)+delta(v>>6))[ix]&255))
        s.run(c.ops,start=cut)
        ix=np.flatnonzero(s.get_word(U,True)!=u)[:6]
        if len(ix):raise ValueError(('high',v[ix],s.get_word(U,True)[ix],u[ix]))
        assert not s.q[c.free].any() and np.array_equal(prev[20:29],s.q[20:29])
        s.run(rev)
        assert np.array_equal(prev,s.q) and not s.ang.any() and not s.sign.any()
    print('verified',len(p),'inputs',flush=True)
if __name__=='__main__':
    mid=make()
    print(price(mid[0]),flush=True)
    validate(mid)
    assemble('window',mid)
