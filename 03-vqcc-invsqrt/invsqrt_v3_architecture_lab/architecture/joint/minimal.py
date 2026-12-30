"""Fit all fifteen exact handoffs into 36 physical wires.
Only the three crowded rows need special allocation. The low columns are
known before H0, and some are determined by the prefix after H-1.
"""
from compact import *

def record(c,i,j,regs,mode):
    c.handoffs.append((i,j,len(c.ops),regs,mode))

def slices(data,start,tgt,carry,prev):
    cols=[list(u) for u in data[start:start+len(tgt)]]+[[] for _ in carry]
    for j,q in enumerate(prev):cols[j].append(var(q))
    return simple(cols)

def busy(c,i,sig,tgt):
    if i>=2:return packet_row(c,i,sig,tgt)
    if i==0:central(c,sig,tgt)
    else:adjacent(c,i,sig,tgt)
    c.checks.append((i,None,[],len(c.ops),tgt))

def adjacent(c,i,sig,tgt):
    s=sig[-1]
    data=operands(None,i,list(map(var,sig)),list(map(var,V)))
    w0,_,_,last=GROUPS[5-i]
    prev=tgt[w0-1]
    if i==1:
        # x_low=0, B=3 or 1. The high bit of the result in the
        # complemented frame IS the carry out of this 2-bit packet.
        c.x(tgt[0])
        frame(c,s,tgt)
    else:
        # x_low is one in the normal frame. The first addition is 1+1.
        # Its data bit stays unchanged and also supplies the constant carry.
        frame(c,s,tgt[1:])
    record(c,i,0,[prev],'alias')
    if i==1:
        # During the next two packets both outputs are affine in s.
        c.cx(s,tgt[0]);c.xor(tgt[1],ONE,s)
        c.free_(tgt[:2])
        c.free=tgt[:2]+[q for q in c.free if q not in tgt[:2]]
    block1=tgt[w0:w0+6]
    block2=tgt[w0+6:w0+12]
    block3=tgt[-last:]
    a=c.alloc(2)
    if i==1:
        col=[list(u) for u in data[w0:w0+6]]+[[],[]]
        col[0].append(1^var(s))
        cols=simple(col)
    else:
        cols=slices(data,w0,block1,a,[prev])
    kind=packet(c,cols,block1,a)
    record(c,i,1,a,kind)
    # After H-1 the two low bits are 1 and 1 XOR Z0 XOR Z1 XOR h0.
    # Return them to the clean bank while the two high packets are active.
    def low_bit():
        z=sig[:6][::-1]
        for q in z[:4]:c.cx(z[4],q)
        p=np.arange(64,dtype=np.int64)
        vals=cubic((2*(p&15)+1)<<12,257+((p>>4)<<6),5,2)
        xor_fn(c,z[:4]+V[5:],tgt[1:2],vals&1)
        for q in z[:4]:c.cx(z[4],q)
        # Complementation cancels the 1 and the latest sign.
        c.cx(sig[-2],tgt[1])
    def lend():
        c.x(tgt[0]);c.free_([tgt[0]])
        low_bit();c.free_([tgt[1]])
    def restore():
        c.reclaim([tgt[1]]);low_bit()
        c.reclaim([tgt[0]]);c.x(tgt[0])
    if i==-1:lend()
    b=c.alloc(2)
    cols2=slices(data,w0+6,block2,b,a)
    kind=packet(c,cols2,block2,b)
    record(c,i,2,b,kind)
    packet(c,slices(data,w0+12,block3,[],b),block3,[])
    at=len(c.ops)
    debt=[c.hmr(w) for w in a+b]
    def repair():
        c.free_(b)
        if i==-1:restore()
        packet(c,cols,block1,a,True)
        if i==-1:lend()
        c.reclaim(b)
        packet(c,cols2,block2,b,True)
        for q,m in zip(a+b,debt):c.z(q,m)
    c.install(at,repair)
    c.free_(a+b)
    if i==-1:restore()
    else:
        c.reclaim(tgt[:2])
        c.cx(s,tgt[0]);c.xor(tgt[1],ONE,s)
    frame(c,s,tgt if i==1 else tgt[1:])

def low_functions():
    # Static high three bits of a 5-bit packet and its two-bit carry.
    # Enumerate eight local controls at *compile time*. The result is
    # reduced into Boolean products. There is no call to the old correction.
    p=np.arange(256,dtype=np.int64)
    s=p&1
    a=1-2*s
    m=31-2*((p>>1)&31)
    h=cubic((63-2*(p&63))<<12,257+((p>>6)<<6),5,2)
    # X mod 16 is 4 after H1, or 11 in the complemented frame.
    T=(np.where(s,4,11)+((4*m)&31)+((8*m+3*a)&31)+((2*a*h)&31))>>4
    assert min(T)>=0 and max(T)<=6
    return T,(a*h<0).astype(np.int64)

def central(c,sig,tgt):
    s=sig[-1]
    ctl=sig[::-1]+V[5:]
    top,neg=low_functions()
    # Release the four known bits of X. The free bank grows from 2 to 6.
    c.x(tgt[2]);c.free_(tgt[:4])
    frame(c,s,tgt[4:])
    a=c.alloc(2)
    def first(rev):
        tmp=c.alloc()[0]
        xor_fn(c,ctl,[tmp]+a,top)
        q=tgt[4]
        if rev:c.x(q)
        product(c,[q,tmp,a[0]],a[1],dirty(c,[q,tmp]+a,1))
        c.ccx(q,tmp,a[0])
        if rev:c.x(q)
        else:c.cx(tmp,q)
        xor_fn(c,ctl,[tmp],top&1)
        c.free_([tmp])
    first(False)
    record(c,0,0,a,'static-low')
    sign=c.alloc()[0]
    xor_fn(c,ctl,[sign],neg)
    data=operands(None,0,list(map(var,sig)),list(map(var,V)),[0,0,0,var(sign)])
    b=c.alloc(3)
    mid=tgt[5:11]
    high=tgt[11:]
    cols=slices(data,5,mid,b,a)
    kind=packet(c,cols,mid,b)
    record(c,0,1,b,kind)
    packet(c,slices(data,11,high,[],b),high,[])
    at=len(c.ops)
    debt=[c.hmr(w) for w in a+b]
    def repair():
        c.free_(b)
        first(True)
        c.reclaim(b)
        packet(c,cols,mid,b,True)
        for q,m in zip(a+b,debt):c.z(q,m)
    c.install(at,repair)
    c.free_(a+b)
    xor_fn(c,ctl,[sign],neg)
    c.free_([sign])
    frame(c,s,tgt[4:])
    c.reclaim(tgt[:4])
    c.x(tgt[0])
    minus_cube(c,tgt[1:4],sig)
    # -6ma mod 8 = 2 + 4*(1 XOR s XOR previous sign).
    c.cx(tgt[2],tgt[3]);c.x(tgt[2])
    c.xor(tgt[3],ONE,s,sig[-2])

def minus_cube(c,dst,sig):
    z=sig[:6][::-1]
    for q in z[:4]:c.cx(z[4],q)
    p=np.arange(64,dtype=np.int64)
    mag=cubic((2*(p&15)+1)<<12,257+((p>>4)<<6),5,2)
    xor_fn(c,z[:4]+V[5:],dst,mag)
    for q in z[:4]:c.cx(z[4],q)
    # Negation leaves bit 0 fixed and complements bit j if any lower
    # digit is one, provided the original displacement was positive.
    h=sig[0]
    c.x(h)
    u,v,w=dst
    c.x(u);c.x(v)
    t=c.and_compute(u,v)
    c.x(t);c.ccx(h,t,w);c.x(t)
    c.and_erase(u,v,t)
    c.x(u);c.x(v)
    c.ccx(h,u,v)
    c.x(h)

def initial_base(c,dst,sig):
    minus_cube(c,dst,sig)
    z=15-np.arange(16,dtype=np.int64)
    poly=(-1-3*z*(z+1)//2)%8
    spare=c.alloc(3)
    at=len(c.ops)
    xor_fn(c,sig[::-1][:4],spare,poly)
    back=c.mirror(c.ops[at:])
    add0(c,spare,dst)
    c.ops.extend(back)
    c.free_(spare)

def one_spare(c,hi,lo):
    # Only one clean wire is available. The comparison threshold has
    # three disjoint terms and the exceptional-cell sign aliases lo[6].
    l=c.alloc()[0]
    h=lo[6]
    at=len(c.ops)
    c.x(lo[5]);c.cx(lo[5],h)
    for q in lo[:5]:c.cx(lo[5],q)
    c.xor(l,ONE,h)
    c.ccx(lo[4],lo[3],l)
    c.x(lo[3])
    product(c,lo[:5][1:],l,dirty(c,lo+[l],2))
    c.x(lo[1]);c.x(lo[5])
    product(c,lo[:6],l,dirty(c,lo+[l],4))
    c.x(lo[1]);c.x(lo[5]);c.x(lo[3])
    for q in lo[:5]:c.cx(lo[5],q)
    undo=c.mirror(c.ops[at:])
    for w in hi:c.xor(w,ONE,lo[5],h)
    add0(c,[l,h],hi)
    for w in hi:c.xor(w,ONE,lo[5],h)
    c.ops.extend(undo)
    c.free_([l])
    for j in range(5,0,-1):
        x=np.arange(1<<j,dtype=np.int64)
        xor_fn(c,lo[:j],[lo[j]],((3*x+34)>>j)&1)

def build_minimal():
    c,r=start(36)
    c.handoffs=[]
    sig=front(c,r,busy)
    return c,streamed_tail(c,r,sig,one_spare,initial_base)

if __name__=='__main__':publish('q36',build_minimal)

