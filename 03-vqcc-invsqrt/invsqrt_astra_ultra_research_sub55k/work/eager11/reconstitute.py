# SPDX-License-Identifier: Apache-2.0
from core import A
THRESHOLDS = [16647158, 16393005, 16146493, 15907286, 15675062, 15449524, 15230381, 15017367, 14810231, 14608733, 14412643, 14221747, 14035842, 13854733, 13678239, 13506187, 13338407, 13174747, 13015053, 12859183, 12707004, 12558383, 12413202, 12271334, 12132676, 11997116, 11864550, 11734884, 11608020, 11483870, 11362348, 11243371, 11126859, 11012738, 10900933, 10791375, 10683998, 10578739, 10475531, 10374317, 10275042, 10177647, 10082083, 9988297, 9896238, 9805862, 9717122, 9629972, 9544372, 9460281, 9377658, 9296467, 9216669, 9138229, 9061113, 8985288, 8910721, 8837382, 8765240, 8694266, 8624433, 8555712, 8488078, 8421505]

def anf(values):
    out=list(map(int,values));k=len(out).bit_length()-1
    assert len(out)==1<<k
    for j in range(k):
        for i in range(len(out)):
            if (i>>j)&1:out[i]^=out[i^(1<<j)]
    return out
def monomials(c,addr,emit,prev=None,mask=0,start=0):
    emit(mask,prev)
    for j in range(start,len(addr)):
        t=addr[j] if prev is None else c.and_compute(prev,addr[j])
        monomials(c,addr,emit,t,mask|(1<<j),j+1)
        if prev is not None:c.and_erase(prev,addr[j],t)
def lookup(c,addr,wires,values,L=None):
    k=len(addr);L=(k//2 if L is None else L)
    assert len(values)==1<<k and max(values)<1<<len(wires)
    coef=anf(values);assert anf(coef)==list(values)
    def writeout(m,ctrl):
        v=coef[m]
        while v:
            a=v&-v;i=a.bit_length()-1;v-=a
            if ctrl is None:c.x(wires[i])
            else:c.cx(ctrl,wires[i])
    start=len(c.ops)
    monomials(c,addr,writeout)
    def undo():
        marks=[c.hmr(w) for w in wires]
        c.free_(wires)
        bank=[None];edges=[]
        for j,q in enumerate(addr[:L]):
            bank.append(q)
            for i in range(1,1<<j):
                w=c.and_compute(bank[i],q)
                bank.append(w);edges.append((bank[i],q,w))
        assert len(bank)==1<<L
        def sign(mask,r):
            for m,l in enumerate(bank):
                v=coef[m|(mask<<L)]
                while v:
                    a=v&-v;mb=marks[a.bit_length()-1];v-=a
                    if r is not None and l is not None:c.cz(l,r,mb)
                    elif r is not None:c.z(r,mb)
                    elif l is not None:c.z(l,mb)
                    else:c.neg(mb)
        monomials(c,addr[L:],sign)
        for e in reversed(edges):c.and_erase(*e)
        c.reclaim(wires)
    c.install(start,undo)

def reconstruct(c,v,reg):
    # The high quotient bits in this slice are in the negative frame. The two
    # low coordinates are still actual remainder digits. The sign of a
    # modular 18-bit difference distinguishes the adjacent odd/even bins.
    old=c.cap,c.free[:],c.live
    c.cap=68
    c.free=list(range(c.cap-1,35,-1))+c.free
    c.live=c.cap-len(c.free)
    assert len(c.free)==35
    b=c.alloc(18)
    n=len(c.ops)
    lookup(c,v[1:],b,[(-w)&((1<<18)-1) for w in THRESHOLDS])
    clean=c.rev(c.ops[n:])
    src=reg[4:22]
    c.flip(src[2:])
    edges=[];last=None
    for j in range(17):
        r,k=A._maj_compute(c,b[j],src[j],last)
        edges.append((b[j],src[j],last,r,k));last=r
    c.xor(v[0],src[17],b[17],last)
    for u in reversed(edges):A._maj_erase(c,*u)
    c.flip(src[2:])
    c.ops.extend(clean)
    c.free_(b)
    assert len(c.free)==35
    c.cap,c.free,c.live=old

def retirement(c,v,reg):
    c.eager_debt=c.bit()
    def repair():
        reconstruct(c,v,reg)
        c.z(v[0],c.eager_debt)
    c.install(len(c.ops),repair,c.free+c.extra)
    c.extra.append(v[0])
