"""Implement the seven symmetric functions on three small counters.
No register for a list of the fourteen 3-bit operands is allocated.
"""
from compact import *
from gates import affine

def first_votes(c,sig,a,bc):
    # Half of the folded cube with sign reversed. Its bits go straight
    # to the unit, two and four counters, in that order.
    z=sig[:6][::-1]
    ctl=z[:4]+V[5:]+[z[5]]
    for q in z[:4]:c.cx(z[4],q)
    p=np.arange(128,dtype=np.int64)
    mag=cubic((2*(p&15)+1)<<12,257+(((p>>4)&3)<<6),5,2)
    vals=np.where(p>>6,mag,-mag)%8
    outs=([a[0]] if a else [])+[bc[0],bc[2]]
    xor_fn(c,ctl,outs,vals if a else vals>>1)
    for q in z[:4]:c.cx(z[4],q)
    # A second vote per counter from -3 times the triangular number.
    # This depends on the low four Z bits alone.
    arg=np.arange(16,dtype=np.int64)
    u=15-arg
    tri=(-3*u*(u+1)//2)%8
    select=sig[::-1][:4]
    for j,dst in enumerate([a,bc[:2],bc[2:]]):
        if not dst:continue
        if j==2:
            xor_fn(c,select,dst,(tri>>j)&1)
        else:
            t=c.alloc()[0]
            at=len(c.ops)
            xor_fn(c,select,[t],(tri>>j)&1)
            back=c.mirror(c.ops[at:])
            c.ccx(t,dst[0],dst[1])
            c.cx(t,dst[0])
            c.ops.extend(back)
            c.free_([t])

def count_bit(c,M,tail,digit,idx,dst):
    # The low vote toggles the first bit and conditionally propagates into
    # the next one or two positions. Only one operand bit is evaluated.
    g=Graph(c.cap)
    m=list(map(var,M))
    if idx<0:
        bit=g.heap([[m[j],1^m[j+11]] for j in range(digit+1)])[-1]
    else:
        carry=m[idx-1]^1 if idx else 1
        for t in range(digit):
            carry=g.mul(carry,m[idx+t]^1)
        bit=g.mul(var(tail[idx])^1,m[idx+digit]^1^carry)
    for j,q in enumerate(dst):
        g.actions.append((q,bit))
        if j+1<len(dst):bit=g.mul(bit,var(q))
    g.emit(c)

def features(c,M,tail,a,bc):
    for i in range(-1,11):
        count_bit(c,M,tail,0,i,a)
    at=len(c.ops)
    for j,dst in [(1,bc[:2]),(2,bc[2:])]:
        for i in range(-1,11):
            count_bit(c,M,tail,j,i,dst)
    back=c.mirror(c.ops[at:])
    link=c.and_compute(a[1],bc[0])
    c.features=(c.ops[-1],a+bc+[link])
    c.xor(a[2],link,bc[1],bc[2])
    c.and_erase(a[1],bc[0],link)
    c.cx(bc[0],a[1])
    c.ops.extend(back)

def recode(c,hi,lo,inverse):
    # The sign of the exceptional cell is already on lo[6] after the
    # two initial CNOTs. Use it in place. Four clean products suffice.
    g=Graph(c.cap)
    carry=1
    for j in range(1,6):
        x=var(lo[j-1])
        g.actions.append((lo[j],x^carry^int(j==5)))
        if j<5:carry=g.maj(x,var(lo[j]),carry)
    def digits(undo=False,g=g):
        at=len(c.ops)
        g.emit(c)
        if undo:c.ops[at:]=c.mirror(c.ops[at:])
    if inverse:digits(True)
    at=len(c.ops)
    l=c.alloc()[0]
    c.x(lo[5]);c.cx(lo[5],lo[6])
    h=lo[6]
    for j in range(5):c.cx(lo[5],lo[j])
    # x < 21, or x == 21 on the upper half. Keep only the
    # four interior products and toggle the target on the final AND.
    inner=len(c.ops)
    c.x(lo[5])
    t=c.and_compute(lo[0],lo[5])
    c.x(t);c.x(lo[1])
    v=c.and_compute(lo[1],t)
    c.x(v)
    w=c.and_compute(lo[2],v)
    c.x(lo[3]);c.x(w)
    u=c.and_compute(lo[3],w)
    c.x(u)
    revert=c.mirror(c.ops[inner:])
    c.x(l);c.ccx(lo[4],u,l)
    c.ops.extend(revert)
    c.free_([t,v,w,u])
    c.cx(h,l)
    back=c.mirror(c.ops[at:])
    for w in hi:c.xor(w,lo[5],h,None if inverse else ONE)
    plus(c,[l,h],hi)
    for w in hi:c.xor(w,lo[5],h,None if inverse else ONE)
    c.ops.extend(back)
    c.free_([l])
    if not inverse:digits()

def build_exact(cap=43):
    c,r=start(cap)
    c.handoffs=[]
    sig=front(c,r,packet_row)
    c.tag('CLEAR_BC')
    c.x(r[-6]);c.free_([r[-6]])
    a=[r[i] for i in (-5,-4,-3)]
    bc=c.alloc(3)
    def clear():
        at=len(c.ops)
        first_votes(c,sig,None,bc)
        c.ops[at:]=c.mirror(c.ops[at:])
    c.install(len(c.ops),clear)
    c.tag('SLOPE')
    hx=c.alloc(2)
    lo=sig[::-1]
    bank=c.free[:]
    c.flip(lo);c.x(hx[0])
    recode(c,V+hx,lo,False)
    M=lo[1:6]+V+hx
    r[-6]=c.alloc()[0]
    c.x(r[-6])
    tail_rows(c,M,r)
    c.tag('SEVEN')
    c.xor(r[-6],ONE,M[10]);c.free_([r[-6]])
    at=len(c.ops)
    debt=[c.hmr(q) for q in a]
    def restore():
        features(c,M,[r[9-i] for i in range(11)],a,bc)
        for q,m in zip(a,debt):c.z(q,m)
    c.install(at,restore)
    assert set(c.free)==set(bank)
    c.free=bank
    c.tag('UNSLOPE')
    recode(c,V+hx,lo,True)
    c.x(hx[0]);c.flip(lo)
    c.free_(hx)
    c.tag('INITIAL_VOTES')
    c.install(len(c.ops),lambda:first_votes(c,sig,a,bc))
    c.free_(bc+a)
    c.x(r[16])
    c.residual=r
    c.retained=[]
    return c,[r[i] for i in range(-2,17)]

if __name__=='__main__':
    publish('seven43',build_exact)

