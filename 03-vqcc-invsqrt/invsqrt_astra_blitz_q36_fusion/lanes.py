# SPDX-License-Identifier: Apache-2.0
"""Six four-way rotations, with moving thresholds and measured token products."""
from core import *
from contextlib import contextmanager
from logic import plain
from itertools import combinations

def stage1(c,word,F):
    a,b=F[:2]
    for g in range(6):
        i=1+4*g
        u,w,x,z=word[i:i+4]
        c.cx(u,x); c.cx(w,z)
        c.ccx(b,x,u)
        c.cx(a,b); c.ccx(b,z,w); c.cx(a,b)
        c.cswap(a,u,w)
        c.cswap(a,x,z)
        c.cx(u,x); c.cx(w,z)

@contextmanager
def pair(c,F,value):
    a,b=F
    if not value&1:c.x(a)
    if not value&2:c.x(b)
    yield a,b
    if not value&2:c.x(b)
    if not value&1:c.x(a)

def step(c,F,r):
    a,b,l,h=F
    with pair(c,[a,b],r) as args:
        t=c.and_compute(*args)
        c.ccx(t,l,h)
        c.cx(t,l)
        c.and_erase(*args,t)

def xor_set(lst):
    s=set()
    for w in lst:
        if w is not None:s.symmetric_difference_update([w])
    return sorted(s,key=str)

def rotate(c,word,F,coeff):
    a,b,l,h=F
    assert len(c.free)==2 and len(word)==25
    def phase(t,j):
        if j==35:c.z(t);return
        if j==34:c.zp(t,1<<62);return
        if j==33:
            if coeff["add_t"]:c.x(t)
            c.zp(t,-(1<<61) if coeff["add_t"] else (1<<61))
            if coeff["add_t"]:c.x(t)
            return
        ang=coeff["angles"][j]
        if ang==0:return
        inv=coeff["mask"][j]
        if inv:c.x(t)
        c.zp(t,-ang if inv else ang)
        if inv:c.x(t)
    # Complementing the eighth-turn bit supplies -1/8; add a quarter.
    if coeff["add_t"]:
        x=c.alloc()[0];c.x(x);c.zp(x,1<<62);c.x(x);c.free_([x])
    phase(word[0],0)
    start=len(c.ops)
    stage1(c,word,F)
    undo=c.mirror(c.ops[start:])
    for r in (3,2,1,0):
        if r<3:step(c,F,r+1)
        # p = floor((k+3-r)/4). p=3 can occur only for r=0,1.
        # When r>=2 the fourth selector is impossible. Hold the
        # low-pair equality then to supply the leading constant one.
        if r>=2:
            with pair(c,[a,b],r) as args:z=c.and_compute(*args)
        else:z=c.and_compute(l,h)
        for g in range(9):
            j=1+r+4*g
            if j>34:continue
            if r<2 and g==7:
                c.and_erase(l,h,z)
                z=None
            def pick(p):
                if g-p<0:return word[0]
                if g-p>5:return None
                return word[1+r+4*(g-p)]
            d=[pick(i) for i in range(4)]
            lin=xor_set(d[:1])
            prods=[]
            cubic=[]
            for w,p in [(l,1),(h,2)]:
                s=xor_set([d[0],d[p]])
                if s:prods.append(([w],s))
            if r<2:
                s=xor_set(d)
                if s:
                    if z is None:cubic.append((l,h,s))
                    else:prods.append(([z],s))
            if g>=6:
                # The leading one at y25 contributes on exactly k=j-25.
                # p=3 and k mod 4=r are disjoint, allowing its correction
                # term to be omitted from this equality test.
                selector=[[ONE,l,h],[l],[h]][g-6]
                if r>=2:prods.append(([z],selector))
                elif g==6:
                    if r==0:lin=xor_set(lin+selector+[z])
                    else:prods.append(([a],selector+[z]))
                else:cubic.append((a,b,selector,r))
            t=c.alloc()[0]
            @contextmanager
            def form(S):
                u=next(i for i in S if i!=ONE)
                others=[i for i in S if i!=u]
                c.xor(u,*others)
                yield u
                c.xor(u,*reversed(others))
            def gates(bit=None):
                if bit is None:c.xor(t,*lin)
                else:
                    for w in lin:
                        if w==ONE:c.neg(bit)
                        else:c.z(w,bit)
                for s,t2 in prods:
                    with form(s) as u,form(t2) as v:
                        if bit is None:c.ccx(u,v,t)
                        else:c.cz(u,v,bit)
                for u,v,ss,*cond in cubic:
                    with pair(c,[u,v],cond[0] if cond else 3),form(ss) as w:
                        if bit is None:
                            btmp=c.and_compute(u,v)
                            c.ccx(btmp,w,t)
                            c.and_erase(u,v,btmp)
                        else:
                            c.cand_compute(u,v,t,bit)
                            c.cz(t,w,bit)
                            c.cand_erase(u,v,t,bit)
            gates()
            phase(t,j)
            m=c.hmr(t)
            gates(m)
            c.free_([t])
        if r>=2:
            with pair(c,[a,b],r) as args:c.and_erase(*args,z)
        elif z is not None:c.and_erase(l,h,z)
    # The fourth step advances every original high digit once. Subtract
    # one modulo four by a NOT and CNOT.
    step(c,F,0)
    c.x(l);c.cx(l,h)
    c.ops.extend(undo)
    c.cz(b,h)

def junk(y,k):
    return (y<<k)|((y&1)*((1<<k)-1))

def check():
    from core import K
    rng=np.random.default_rng(42)
    n=8192
    k=rng.integers(0,11,n)
    y=rng.integers(1<<25,1<<26,n)
    w=junk(y,k)
    c=Tape(36);c.tag('END');c.alloc(12)
    F=list(range(25,29))
    coef=dict(add_t=True,mask=[True]*33,angles=[1<<(28+j) for j in range(33)])
    rotate(c,list(range(25)),F,coef)
    s=K.Sim(n,36)
    s.set_word(range(25),y);s.set_word(F,k);q=s.q.copy()
    s.run(c.ops)
    v=(s.ang+(s.sign.astype(np.uint64)<<63)).view(np.int64)
    delta=v-((w+1)<<28)
    bad=np.flatnonzero(delta)
    print(c.toffolis_exp(),len(bad),[(int(k[i]),int(y[i]),int(delta[i]>>28)) for i in bad[:15]])
    assert not len(bad) and np.array_equal(q,s.q)
if __name__=='__main__':check()
