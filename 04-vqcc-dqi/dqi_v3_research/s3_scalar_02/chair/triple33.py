# SPDX-License-Identifier: Apache-2.0
"""Degree 1, 2 and 3 drops at 24 concurrent scratch wires. Before the
solver, a reversible pivot test applies an involution to the short systems.
It has no input-specific parameters and it never stores a degree tape.
"""
from lift33 import *
from chart33 import shift
def small_zero(s,w,t,control):
    # 13-control zero test with 10 helpers. Release the first AND,
    # then recompute it only to pay the second mask. No data are read.
    if len(s.spare)>=11:
        zero(s,w,t,control);return
    assert len(s.spare)==10 and len(w)==12
    def pay(a,b,q):
        z=s.hmr(q);s.pay_cz(z[0],a,b);s.settle(z)
    for bit in w:s.x(bit)
    lo=s.alloc(1);s.ccx(control,w[0],lo)
    hi=s.alloc(1);s.ccx(lo,w[1],hi)
    pay(control,w[0],lo)
    book=[];p=hi
    for bit in w[2:-1]:
        a=s.alloc(1);s.ccx(p,bit,a);book.append((p,bit,a));p=a
    s.ccx(p,w[-1],t)
    for row in reversed(book):pay(*row)
    lo=s.alloc(1);s.ccx(control,w[0],lo)
    pay(lo,w[1],hi);pay(control,w[0],lo)
    for bit in w:s.x(bit)
def chart(s,w,dual,back):
    ab=[w[:36:2],w[1:36:2]]
    rows=[w[36:70:2],w[37:70:2]]
    def translate():
        for r in ab:mat(s,r,shift(17).tolist())
        for r in rows:mat(s,r,(shift(16).T if dual else shift(16)).tolist())
    if not back:translate()
    b0=ab[1][0]
    z=mark(s,b0);s.x(z)
    for row in ab+rows:
        for i in range(len(row)//2):cswap(s,z,row[i],row[-i-1])
    s.x(z);drop(s,b0,z)
    if back:translate()
    assert s.live==865
def clock(s,a,c,prior,Y,up,rev,price,join=None):
    k=len(c)
    def watch(key,t):
        price[key]+=s.t_count()-t
        return s.t_count()
    def second():
        # No monomial stops on a squarefree #76 pair. After a jump the
        # incoming leading coefficient is zero on every continuation step.
        if prior is not None:
            ctrl=mark(s,prior[0] if up else a[0])
            cswap(s,ctrl,a[0],prior[0])
            drop(s,a[0] if up else prior[0],ctrl)
    def switch(j):
        if j is not None:
            for a0,b0 in zip(c[:-1],a[2:],strict=True):cswap(s,j,a0,b0)
    combine=(up==rev and k>=5)
    def tail():
        if combine:common(s,a,c,Y)
        else:trunc(s,a,c)
    def spill():
        correction(s,a,c)
    def rows():
        if combine:return
        for v in Y:
            for x,y in zip(c[1:][::-1],v[:k-1],strict=True):
                if up!=rev:xorprod(s,x,y,v[k-1])
                else:xorprod(s,x,v[k-1],y)
    old=s.t_count()
    if up:second()
    j=mark(s,c[0]) if k>1 else None
    b=s.alloc(1) if k>=3 else None
    if b is not None:zero(s,a[2] if up else c[1],b,j)
    if j is not None:model.rotate_one(s,j,c,False)
    if b is not None:model.rotate_one(s,b,a[2:] if up else c[:-1],False)
    if up:switch(j)
    old=watch('control',old)
    if up:tail();old=watch('joint' if combine else 'den_products',old)
    if up:rows();old=watch('row_products',old)
    heads=[v[k-1] for v in Y]
    # At most one collection of targets can be changed before forming
    # their reciprocal. In particular a[1] must still hold c[0]*q0.
    pending=[]
    if up:pending.append(scale_hold(s,c[0],a[1]))
    if rev:pending.extend(scale_hold(s,c[0],h) for h in heads)
    old=watch('scale',old)
    u=make18(s,c[0]);old=watch('inverse',old)
    erase(s,u,pending)
    def group(xs,divide,cross_inside=False):
        nonlocal j,b
        if not xs:return
        m,p=(u,c[0]) if divide else (c[0],u)
        t=s.t_count()
        if j is not None:
            cswap(s,j,p,c[-1])
            if b is not None:
                cswap(s,b,c[-1],c[-2]);small_zero(s,c[-1],b,j);s.release(b)
            drop(s,p,j)
        t=watch('flag_transfer',t)
        debts=[]
        for i,x in enumerate(xs):
            # A correction inside this group only occurs at k >= 4.
            if i==1 and cross_inside:spill()
            debts.append(scale_hold(s,m,x))
        t=watch('scale',t)
        if j is not None:
            j=mark(s,p)
            if b is not None:
                b=s.alloc(1);small_zero(s,c[-1],b,j);cswap(s,b,c[-1],c[-2])
            cswap(s,j,p,c[-1])
        erase(s,p,debts)
        if cross_inside:assert k>=4
        watch('flag_transfer',t)
    if not up:
        if k in (2,3):
            group([a[0]],True);t=s.t_count();spill();watch('scale',t)
            group([a[1]]+([] if rev else heads),True)
        else:group(a[:2]+([] if rev else heads),True,k>1)
    else:
        if k>1:
            t=s.t_count();spill();watch('scale',t)
        group([a[0]],False)
        if not rev:group(heads,True)
    t=s.t_count();pa.unrcpt(s,c[0],u,False);t=watch('inverse',t)
    if not up:rows();t=watch('row_products',t)
    if not up:tail();t=watch('joint' if combine else 'den_products',t)
    if not up:switch(j)
    if b is not None:model.rotate_one(s,b,c[:-1] if up else a[2:],True)
    if j is not None:
        model.rotate_one(s,j,c,True)
        if b is not None:zero(s,c[1] if up else a[2],b,j);s.release(b)
        drop(s,c[0],j)
    if not up:second()
    watch('control',t)
    assert s.live==865

def center(s,steps,Y,rev):
    for i in (reversed(range(17)) if rev else range(17)):
        a,c,prior=steps[i];q=a[0];k=len(c)
        def continuation(delta,swap):
            if i<delta:return
            p=steps[i-delta][0];z=mark(s,p[0])
            m=z
            if delta==2:
                m=s.alloc(1);zero(s,prior[0],m,z)
            if swap:
                for r in Y:cswap(s,m,r[k-2+delta],r[k-1+delta])
            else:
                h,remove=mask(s,m,p[1])
                for r in Y:xorprod(s,h,r[k-1+delta],r[k-1])
                remove()
            if delta==2:
                zero(s,prior[0],m,z);s.release(m)
            drop(s,p[0],z)
        def adjacent():
            for d in (1,2):continuation(d,False)
        def exchange():
            for d in ((2,1) if rev else (1,2)):continuation(d,True)
        if rev:exchange()
        else:adjacent()
        def choose():
            controls=[]
            for j in range(i+1,min(i+3,17)):
                b=mark(s,q);x=steps[j][0][0]
                cadd(s,b,x,q);controls.append((b,x))
            return controls
        def close(controls):
            for b,x in reversed(controls):
                cadd(s,b,x,q);drop(s,q,b)
        b=choose()
        if rev:debt=[scale_hold(s,q,r[k-1]) for r in Y]
        v=make18(s,q)
        if rev:erase(s,v,debt)
        else:
            close(b)
            debt=[scale_hold(s,v,r[k-1]) for r in Y]
            b=choose();erase(s,q,debt)
        pa.unrcpt(s,q,v,False);close(b)
        if rev:adjacent()
        else:exchange()

def program(s,w,rev,join=None,shifted=True):
    steps=model.arrange(w);Y=[w[36:70:2],w[37:70:2]]
    price=Counter();t=s.t_count()
    def pay(key,f,*args):
        start=s.t_count();f(s,*args);price[key]+=s.t_count()-start
    if rev:pay('triangle',model.df.outlet,model.order(w),True)
    else:pay('inlet',model.df.inlet,w,False)
    if shifted:pay('chart',chart,w,rev,False)
    pay('inlet',model.four.initial,w[:36:2],w[1:36:2],False)
    for a,c,pr in steps:clock(s,a,c,pr,Y,False,rev,price,join)
    pay('center',center,steps,Y,rev)
    for a,c,pr in reversed(steps):clock(s,a,c,pr,Y,True,rev,price,join)
    pay('inlet',model.four.initial,w[:36:2],w[1:36:2],True)
    if shifted:pay('chart',chart,w,not rev,True)
    if rev:pay('inlet',model.df.inlet,w,True)
    else:pay('triangle',model.df.outlet,model.order(w),False)
    assert s.t_count()-t==sum(price.values()),(s.t_count()-t,price)
    return dict(price)
