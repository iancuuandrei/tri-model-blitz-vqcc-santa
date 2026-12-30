# SPDX-License-Identifier: Apache-2.0
"""A controlled H sweep with split interpolation, also used in a fixed cut
7->9. Adapted from round 06 astra_seven, with new high coefficient order,
triangular feedback and an earlier internal boundary. No reference operands."""
from local7 import *
from astra_seven import check as prev
from rows35 import wire_layout,make,clear,pa,pack,equal,row,row2
from pivot import add,xorprod,payprod
from chart import axpy,hold,vdm,powrow
from hybrid import couple
from hwalk import encodeH
erase=prev.erase
high=prev.high
C=852

from bank7 import square_pair,settle

def grouped(m,end=9):
    return [k for k in range(1,end-m) if not (m==2 and k==2)] if end-m>=4 else []
def give(s,w,L,M,H,k,m):
    square_pair(s,w,L,M,H[2*k:2*k+2],k in grouped(m))

def inject(s,d,q,H,t,A,L,M,k):
    """A=a1 or a bypass payload. L and M vanish on every bypass.
    At k=4,m=2 q[0] is the old constant. At k=2,3 it holds a[2:].
    No references, packet oracle or overwritten H enter the calculation.
    """
    m = len(q)
    R = s.alloc(12)
    terms = []
    def prod(l,r):
        xorprod(s,l,r,R)
        terms.append((False,l,r))
    def sq(l,r):
        ag.times_square(s,l,r,R)
        terms.append((True,l,r))
    ops = ag.square_ops()
    if k==1:
        sq(t,A)
    elif k==4 and m==1:
        # q0=1 and a4=0. Fold the extra square into the clean word.
        sq(t,A)
        s.apply_linear(R,ops)
    elif k==4 and m==2:
        # Fold the borrowed contribution into the d0 H4 product.
        # (d0+q0)H4 + q0 (sqrt(H4)+t² A)² = d0 H4 + q0 e1².
        D=H[4]
        add(s,q[0],d[0])
        xorprod(s,d[0],D,R)
        add(s,q[0],d[0])
        s.apply_linear(D,ops[::-1])
        ag.times_square(s,t,A,D)
        ag.times_square(s,D,q[0],R)
    elif k<=m+1:
        sq(t,q[k-2])
    if k>=2:
        for i in range(int(k==4 and m==2),min(m,k-2)+1):
            prod(d[i],H[k-i])
    give(s,R,L,M,H,k,m)
    if k==4 and m==1:
        # Pay in the basis used at the output, including the square of t²A.
        ms = s.hmr(R)
        s.apply_linear(t,ops)
        s.apply_linear(A,ops)
        ag.times_square(s,t,A,ms,True)
        s.apply_linear(A,ops[::-1])
        s.apply_linear(t,ops[::-1])
        terms=terms[1:]
    else:
        ms = s.hmr(R)
    if k==4 and m==2:
        ag.times_square(s,D,q[0],ms,True)
        ag.times_square(s,t,A,D)
        s.apply_linear(D,ops)
        add(s,q[0],d[0])
        payprod(s,d[0],D,ms)
        add(s,q[0],d[0])
    for square,l,r in terms:
        if square:
            ag.times_square(s,l,r,ms,True)
        else:
            payprod(s,l,r,ms)
    s.settle(ms)

def upper(s,d,q,H,t,A,L,M,k):
    """Update an already occupied high pair. H[j] remains unmodified on exit.
    For m>=2, k=4,5 use old q0 and q1, k=6 uses a2. q2 and beyond
    hold the new a4,... . For m=1, q0 changed to a2, old q0=1.
    """
    m=len(q)
    if m==1 and k!=6:
        return inject(s,d,q,H,t,A,L,M,k)
    w=s.alloc(12);ops=ag.square_ops()
    def send():
        give(s,w,L,M,H,k,m)
    if m==1:
        assert k==6
        # e6=d0 H6+d1 H5+e2^2, e2=d0 H2+t^2 a2.
        xorprod(s,d[0],H[2],w);ag.times_square(s,t,q[0],w)
        s.apply_linear(w,ops)
        xorprod(s,d[0],H[6],w);xorprod(s,d[1],H[5],w);send()
        ms=s.hmr(w)
        payprod(s,d[0],H[6],ms);payprod(s,d[1],H[5],ms)
        for r in (d[0],H[2],t,q[0]):s.apply_linear(r,ops)
        payprod(s,d[0],H[2],ms);ag.times_square(s,t,q[0],ms,True)
        for r in (d[0],H[2],t,q[0]):s.apply_linear(r,ops[::-1])
        s.settle(ms);return
    assert (m,k) in ((2,4),(2,5),(2,6),(3,4),(3,5),(4,4))
    # Single feedback term q_i * e_j². Borrow H[k] through
    # (d0+q_i) H[k] + q_i (sqrt(H[k])+e_j)^2.
    Z=H[k];v=q[0 if k==6 else k-4]
    def first(dest,pay):
        add(s,v,d[0])
        (payprod if pay else xorprod)(s,d[0],Z,dest)
        add(s,v,d[0])
    def fold():
        if k<6:ag.times_square(s,t,A,Z)
        else:
            # At m=2, k=6 reads the new a2 after the k=2 pair
            # has been updated. The two linear H contributions cancel
            # (L*d2+M*d1)*e2^2 in exactly the same coefficient.
            ag.times_square(s,t,q[0],Z);xorprod(s,d[0],H[2],Z)
    def rest(dest,pay):
        if k<=m+1:ag.times_square(s,t,q[k-2],dest,pay)
        for i in range(1,min(m,k-2)+1):
            (payprod if pay else xorprod)(s,d[i],H[k-i],dest)
    first(w,False)
    s.apply_linear(Z,ops[::-1]);fold()
    ag.times_square(s,Z,v,w);rest(w,False);send()
    ms=s.hmr(w);rest(ms,True);ag.times_square(s,Z,v,ms,True)
    fold();s.apply_linear(Z,ops)
    first(ms,True);s.settle(ms)
def step(s,d,q,H,packet,back):
    """Five words for the pivot, including the two occupied inputs."""
    m = len(q)
    assert 1<=m<=6
    x,y = H[:2]
    if not back:
        u=packet
        pa.on_bypass(s,x,u)
        t=s.alloc(12)
        xorprod(s,d[0],x,t)
        erase(s,x,u,t)
        s.swap(x,t)
        s.release(t)
        a=pa.rcpt(s,x,False)
        s.swap(x,a)
        t=a
        w=s.alloc(12)
        ag.times_square(s,x,y,w)
        pa.on_bypass(s,y,t)
        erase(s,y,t,w,True)
        s.swap(y,w)
        s.release(w)
    else:
        t=packet
        u=make(s,d[0])
        # Preserve the second bypass payload inside the unmasked a1.
        pa.on_bypass(s,x,t)
    L=s.alloc(12)
    xorprod(s,u,x,L)
    erase(s,x,d[0],L)
    if back:
        xorprod(s,L,d[1],y)
        xorprod(s,u,y,x)
        xorprod(s,L,d[1],y)
        s.swap(x,y)
        ag.erase_product(s,L,t,u)
    elif m>=5:
        xorprod(s,d[0],y,x)
        high(s,d,q,L,y,x)
        pa.on_bypass(s,x,u)
        ag.erase_product(s,L,t,u)
    else:
        xorprod(s,d[0],y,u)
        add(s,t,d[1]);xorprod(s,L,d[1],u);add(s,t,d[1])
        s.swap(x,u);s.release(u)
    def lower_half():
        for k in (range(1,min(3,8-m)+1) if back else range(min(3,8-m),0,-1)):
            inject(s,d,q,H,t,x,L,y,k)
    def upper_half():
        for k in (range(4,9-m) if back else range(8-m,3,-1)):
            upper(s,d,q,H,t,x,L,y,k)
    def low():
        if m in (2,3):couple(s,d[1:4],None,[L,y],q[:2])
        if m==4:couple(s,d[1:3],None,[L,y],q[:1])
    def top():
        if m==1:xorprod(s,y,d[1],q[0])
        if m==3:xorprod(s,y,d[3],q[2])
        if m==4:couple(s,d[2:],None,[L,y],q[1:])
    def middle2():
        for k in ([1,3,6,2,0,4,5] if back else [5,4,0,2,6,3,1]):
            if not k:low()
            elif k<=3:inject(s,d,q,H,t,x,L,y,k)
            else:upper(s,d,q,H,t,x,L,y,k)
    if back:settle(s,L,y,H,grouped(m))
    if m==2:middle2()
    elif back:
        lower_half();low();upper_half()
        if m in (3,4):top()
    else:
        top();upper_half();low();lower_half()
    if not back:settle(s,L,y,H,grouped(m))
    u=s.alloc(12)
    xorprod(s,L,t,u)
    if not back:
        # M=u*a1 + d1*u*L. Its former wires hold the product u*L.
        ms=s.hmr(y,release=False)
        payprod(s,u,x,ms)
        xorprod(s,u,L,y)
        payprod(s,d[1],y,ms)
        s.settle(ms)
        erase(s,y,u,L)
        pa.cswap(s,C,x,y)
        xorprod(s,d[0],L,x)
        ag.erase_product(s,u,x,L)
        pa.on_bypass(s,y,t)
        clear(s,d[0],u)
        return t
    if m==1:
        ag.spread(s,y,d[1],[x,q[0]],[1,1])
        add(s,d[1],d[0]);add(s,y,L)
        xorprod(s,d[0],L,x)
        add(s,y,L);add(s,d[1],d[0])
    else:
        if m>=5:high(s,d,q,L,y,x)
        else:xorprod(s,d[1],L,x)
        add(s,y,L);xorprod(s,d[0],L,x);add(s,y,L)
    ag.erase_product(s,u,x,L)
    pa.on_bypass(s,t,u)
    w=s.alloc(12)
    ag.times_square(s,t,y,w)
    erase(s,y,x,w,True)
    s.swap(y,w)
    s.release(w)
    pa.on_bypass(s,y,x)
    s.swap(x,t)
    pa.unrcpt(s,x,t,False)
    w=s.alloc(12)
    xorprod(s,x,u,w)
    erase(s,x,d[0],w)
    s.swap(x,w)
    s.release(w)
    pa.on_bypass(s,x,u)
    return u


def start(s,e,t,back,width):
    x,y=e[:2]
    if not back:t=make(s,x)
    v=s.alloc(12);ag.times_square(s,t,y,v)
    if back:pa.pair_move(s,t,x,y,v)
    group=list(range(1,width+1))
    if back:settle(s,t,v,e,group)
    for k in (group if back else group[::-1]):
        square_pair(s,e[k],t,v,e[2*k:2*k+2],True)
    if not back:settle(s,t,v,e,group)
    if not back:pa.pair_move(s,t,x,y,v)
    pa.erase_y(s,t,y,v)
    if back:clear(s,x,t);return None
    return t

def advance(s,steps,m,t,back,limit):
    d,q,H=steps[m]
    assert limit in (7,9)
    if m==0:return start(s,H,t,back,limit-1)
    if m==limit-1:return row(s,d,q,H[0],H[1],t,back)
    if m==limit-2:return row2(s,d,q,H[0],H[1],t,back,H[2:4])
    if limit==7:return prev.step(s,d,q,H,t,back)
    return step(s,d,q,H,t,back)

def taps(s,steps,t):
    # At m=1, use only H1, the first row and c/d0. Recover S7,S8
    # without reconstituting S[0:14] or the numerator. The t tap is
    # zero when c=0. Mask the final inject on genuinely occupied wires.
    from unit import mask
    d,q,H=steps[1];L,M=d
    def first_two():
        a=s.alloc(12);ag.times_square(s,t,M,a)
        ag.times_square(s,a,L,H[0]);ag.times_square(s,a,M,H[1])
        pa.erase_y(s,t,M,a)
    first_two()
    ag.times_square(s,H[0],L,H[2])
    ag.times_square(s,H[1],M,H[5]);ag.times_square(s,H[2],L,H[6])
    for bit,c in enumerate(d):
        w,done=mask(s,C,c)
        ag.times_square(s,H[5],w,H[12+bit])
        ag.times_square(s,H[6],w,H[14+bit]);done()
    ag.times_square(s,H[1],M,H[5]);ag.times_square(s,H[2],L,H[6])
    ag.times_square(s,H[0],L,H[2])
    first_two()
