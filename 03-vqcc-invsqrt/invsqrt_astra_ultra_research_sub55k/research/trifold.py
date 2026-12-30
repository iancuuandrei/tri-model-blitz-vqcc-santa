# SPDX-License-Identifier: Apache-2.0
"""A nine-bit modular third and a two-clean coupled multiply-accumulate.
The latter consumes a 12-bit word A whose low three bits can be replayed.
A[3:12] <- ((3*A+1)>>3) mod 512, with the low three slots returned clean.
"""
def majority(c,a,b,d,erase=None):
    if erase is not None:c.cx(d,erase)
    c.cx(d,a);c.cx(d,b)
    if erase is None:r=c.and_compute(a,b)
    else:c.and_erase(a,b,erase)
    c.cx(d,b);c.cx(d,a)
    if erase is None:c.cx(d,r);return r
def toggle(c,a,b,d,x,m=None):
    # majority on a,b,d into data or into a fixed sign
    c.cx(d,a);c.cx(d,b)
    if m is None:c.ccx(a,b,x)
    else:c.cz(a,b,m)
    c.cx(d,b);c.cx(d,a)
    if m is None:c.cx(d,x)
    else:c.z(d,m)
def scale_in(c,x):
    """Multiply by 171 mod 512. The inverse multiplies by 3."""
    assert len(x)==9 and len(c.free)>=5
    i0=len(c.ops)
    c.cx(x[0],x[1])
    cr={2:c.and_compute(x[0],x[1])}
    for j in range(2,8):
        c.xor(x[j],x[j-1],cr[j])
        if j==7:break
        cr[j+1]=majority(c,x[j-1],x[j],cr[j])
        if j==2:c.and_erase(x[0],x[1],cr[2])
    c.cx(x[7],x[8])
    toggle(c,x[6],x[7],cr[7],x[8])
    for j in range(6,2,-1):majority(c,x[j-1],x[j],cr[j],cr[j+1])
    z=c.hmr(cr[3]);c.free_([cr[3]])
    # c3 = x1 AND (x0 OR x2). Only its cubic monomial costs anything.
    c.cz(x[1],x[0],z);c.cz(x[1],x[2],z);c.ccz(x[0],x[1],x[2],z)
    def undo():
        ch={2:c.and_compute(x[0],x[1])}
        for j in range(2,7):
            ch[j+1]=majority(c,x[j-1],x[j],ch[j])
            if j==2:c.and_erase(x[0],x[1],ch[2])
        toggle(c,x[6],x[7],ch[7],x[8]);c.cx(x[7],x[8])
        for j in range(7,1,-1):
            if j==2:ch[2]=c.and_compute(x[0],x[1])
            if j<7:majority(c,x[j-1],x[j],ch[j],ch[j+1])
            c.xor(x[j],x[j-1],ch[j])
        c.and_erase(x[0],x[1],ch[2]);c.cx(x[0],x[1])
    c.install(i0,undo)
def multiply(c,A,refresh):
    assert len(A)==12 and len(c.free)>=2
    i0=len(c.ops);debt={};stored={}
    a,b,p=A[:3]
    ci=majority(c,b,p,a)
    for j in (0,1):
        stored[j]=c.hmr(A[j]);c.free_([A[j]])
    for i in range(3,12):
        if i!=11:
            following=majority(c,p,A[i],ci)
            retain=c.alloc()[0];c.cx(A[i],retain)
        c.xor(A[i],ci,p)
        debt[i]=c.hmr(ci);stored[i-1]=c.hmr(p);c.free_([ci,p])
        if i!=11:p=retain;ci=following
    def undo():
        c.reclaim(A[:3]);refresh()
        for i in range(3):c.z(A[i],stored[i])
        def short(j,prev,outcome):
            toggle(c,A[j-2],A[j-1],prev,None,outcome)
        def pair(j,d,m):
            # Two consecutive majorities use adjacent old bits a,b,c.
            # maj(b,c,maj(a,b,d)) = d + (a+d)(b+d) + (1+a+d)(b+d)(c+d).
            x,y,z=A[j-3:j]
            for w in (x,y,z):c.cx(d,w)
            c.cz(x,y,m)
            c.x(x);c.ccz(x,y,z,m);c.x(x)
            for w in (x,y,z):c.cx(d,w)
            c.z(d,m)
        def done(t):
            c.xor(A[11],A[10])
            toggle(c,A[9],A[10],t,A[11])
            short(11,t,debt[11])
        def recover(last,main,finish,owed):
            # Retain exactly two carry locations. A[0] acts as c2.
            carry={2:A[0]};ghosts={}
            def erase(j):
                majority(c,A[j-2],A[j-1],carry[j-1],carry.pop(j))
            def ghost(j):
                x=carry.pop(j);ghosts[j]=c.hmr(x);c.free_([x])
            for j in range(3,last+1):
                carry[j]=majority(c,A[j-2],A[j-1],carry[j-1])
                if j in owed:c.z(carry[j],owed[j])
                if main:
                    c.xor(A[j],A[j-1],carry[j])
                    c.z(A[j],stored[j])
                if 4<=j<last:
                    if j==4:erase(3)
                    else:ghost(j-1)
            finish(carry[last])
            if last>2:erase(last)
            if last>4:ghost(last-1)
            elif last==4:erase(3)
            assert set(carry)=={2}
            for j in range(last-1,3,-1):
                m=ghosts[j]
                def pay(x):
                    if j-1 in ghosts:short(j-1,x,ghosts[j-1])
                    pair(j,x,m)
                c.push_cond(m)
                recover(j-2,False,pay,ghosts)
                c.pop_cond()
                for r in range(4,j):c.bit_store0(ghosts[r],m)
        recover(10,True,done,debt)
    c.install(i0,undo)
