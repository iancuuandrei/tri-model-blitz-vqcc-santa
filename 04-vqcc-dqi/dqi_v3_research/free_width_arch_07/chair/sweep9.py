# SPDX-License-Identifier: Apache-2.0
"""A controlled H sweep with split interpolation, also used in a fixed cut
7->9. Adapted from round 06 astra_seven, with new high coefficient order,
triangular feedback and an earlier internal boundary. No reference operands."""
from local7 import *
from astra_seven import check as prev
from rows35 import wire_layout,make,clear,pa,pack,equal,row,row2
from pivot import add,xorprod,payprod
from prefix import start
from chart import axpy,hold,vdm,powrow
from hybrid import couple
from hwalk import encodeH
erase=prev.erase
high=prev.high
C=852

def upper(s,d,q,H,t,A,L,M,k):
    """Update an already occupied high pair. H[j] remains unmodified on exit.
    For m>=2 the feedback q0 and q1 must still be old. q2 and beyond
    hold the new a4,... . For m=1, q0 changed to a2, old q0=1.
    """
    m=len(q)
    if m==1 and k!=6:
        return prev.inject(s,d,q,H,t,A,L,M,k)
    w=s.alloc(12);ops=ag.square_ops()
    def send():
        ag.times_square(s,w,L,H[2*k])
        ag.times_square(s,w,M,H[2*k+1])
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
            # m=2. Toggle q0 to a2 for exactly one interaction.
            xorprod(s,L,d[2],q[0]);xorprod(s,M,d[1],q[0])
            ag.times_square(s,t,q[0],Z);xorprod(s,d[0],H[2],Z)
            xorprod(s,M,d[1],q[0]);xorprod(s,L,d[2],q[0])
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
            prev.inject(s,d,q,H,t,x,L,y,k)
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
    if back:
        lower_half();low();upper_half()
        if m in (2,3,4):top()
    else:
        top();upper_half();low();lower_half()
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
