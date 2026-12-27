# SPDX-License-Identifier: Apache-2.0
"""Four-lane, two-scratch endpoint for the folded 24+1 word."""
from contextlib import contextmanager
from core import ONE

def spin(c,word,a,b):
    # Neon V4 cyclic transformation on descending bit positions.
    for i in range(24,0,-4):
        u,w,x,z=word[i:i-4:-1]
        c.cx(u,x); c.cx(w,z)
        c.cx(a,b); c.ccx(b,x,u); c.cx(a,b)
        c.ccx(b,z,w)
        c.cswap(a,u,w); c.cswap(a,x,z)
        c.cx(u,x); c.cx(w,z)

@contextmanager
def pair(c,a,b,lane):
    if lane&1:c.x(a)
    if lane&2:c.x(b)
    yield a,b
    if lane&2:c.x(b)
    if lane&1:c.x(a)

def total(*args):
    out=[]
    for w in args:
        if w is None:continue
        if w in out:out.remove(w)
        else:out.append(w)
    return out

@contextmanager
def form(c,items):
    t,*other=items
    c.xor(t,*other)
    yield t
    c.xor(t,*other)

def route(c,F,word,coeff):
    a,b,l,h=F
    assert len(c.free)==2 and len(word)==25
    def phase(t,j):
        if j>35:return
        ang=(1<<(28+j)) if j>32 else coeff['angles'][j]
        if ang==0:return
        flip=coeff['mask'][j] if j<=32 else (j==33 and coeff['add_t'])
        if flip:c.x(t)
        c.zp(t,-ang if flip else ang)
        if flip:c.x(t)
    if coeff['add_t']:
        # -(1-b)/8 + 1/4 = (1+b)/8
        u=c.alloc()[0];c.x(u);c.zp(u,1<<62);c.x(u);c.free_([u])
    phase(word[0],0)
    start=len(c.ops)
    spin(c,word,a,b)
    unspin=c.mirror(c.ops[start:])
    back=[]
    for lane in range(4):
        # p = (lane+k)>>2. The low and high bits of p are l,h.
        # The leading one at position 25 contributes at group g+p=-1
        # only when the within-quartet index r is 3.
        # Filler 6 is the high bit of (lane+k) mod four.
        # It vanishes on the live residue r=0 and is affine in a,b.
        def twist():
            c.cx(b,word[0])
            if lane&1:c.cx(a,word[0])
            if lane&2:c.x(word[0])
        twist()
        def signal(i):
            if i<0:return None
            if i==6:return word[0]
            if i>6:return ONE
            return word[24-lane-4*i]
        with pair(c,a,b,lane):z=c.and_compute(a,b)
        def output(g,lh=None):
            j=24-lane-4*g
            if j>35:return
            ds=[signal(g+p) for p in range(4)]
            linear=ds[0]
            prods=[]
            for select,pos in ((l,1),(h,2)):
                v=total(ds[0],ds[pos])
                if v:prods.append(([select],v))
            if g<0:
                # r=3 excludes p=3 even when the latter is otherwise possible.
                ctl=[[l,h,ONE],[l],[h]][-g-1]
                prods.append((ctl,[z]))
            cp=total(*ds) if lane>=2 else []
            if cp and lh is not None:prods.append(([lh],cp))
            # Constants in affine forms get their own linear term.
            linear0=total(linear)
            terms=[]
            for x,y in prods:
                if y==[ONE]: linear0=total(*linear0,*x)
                else: terms.append((x,y))
            prods=terms
            tmp=c.alloc()[0]
            def gates(m=None):
                for signal0 in linear0:
                    if m is None:c.xor(tmp,signal0)
                    elif signal0==ONE:c.neg(m)
                    else:c.z(signal0,m)
                for x,y in prods:
                    with form(c,x) as u,form(c,y) as v:
                        if m is None:c.ccx(u,v,tmp)
                        else:c.cz(u,v,m)
            gates()
            if cp and lh is None:
                # Release z over the multiply, then recover it from the low flags.
                with pair(c,a,b,lane):c.and_erase(a,b,z)
                z2=c.and_compute(l,h)
                with form(c,cp) as u:c.ccx(z2,u,tmp)
                phase(tmp,j)
                m=c.hmr(tmp)
                with form(c,cp) as u:c.cz(z2,u,m)
                c.and_erase(l,h,z2)
                with pair(c,a,b,lane):restored=c.and_compute(a,b)
                assert restored==z
            else:
                phase(tmp,j)
                m=c.hmr(tmp)
            gates(m)
            c.free_([tmp])
        for g in (-3,-2,-1):output(g)
        # Reuse the same product for the next lane's carry.
        if lane<2:
            for g in range(6):output(g)
        if lane>=2:
            with pair(c,a,b,lane):c.and_erase(a,b,z)
            lh=c.and_compute(l,h)
            for g in range(6):output(g,lh)
            c.and_erase(l,h,lh)
            if lane==3:
                twist()
                break
            with pair(c,a,b,lane):z=c.and_compute(a,b)
        twist()
        c.ccx(z,l,h)
        c.cx(z,l)
        with pair(c,a,b,lane):c.and_erase(a,b,z)
        back.append(lane)
    for lane in reversed(back):
        with pair(c,a,b,lane):z=c.and_compute(a,b)
        c.cx(z,l)
        c.ccx(z,l,h)
        with pair(c,a,b,lane):c.and_erase(a,b,z)
    c.ops.extend(unspin)
