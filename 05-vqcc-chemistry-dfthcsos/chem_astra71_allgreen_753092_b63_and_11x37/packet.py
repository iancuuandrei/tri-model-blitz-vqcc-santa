"""Translate a bank schedule to an explicit Kickmix v2 circuit."""
import numpy as np
from array import array
import struct
from synth import DATA,SIG,bits,span,solve,vec
def encode(ops):
    # Fixed contiguous little-endian public register layout.
    def packet(kind,p):return struct.pack("<QQ",kind,len(p))+p
    spec={17:(5,),33:(3,4),49:(0,1,2),80:(5,6),128:(7,),144:(5,7),160:(3,4,7)}
    stream=[array("I") for _ in range(8)]
    codes=bytearray()
    for c,*a in ops:
        codes.append(c)
        for t,x in zip(spec[c],a,strict=True):stream[t].append(x)
    n=max(45,*(max(x,default=-1) for x in stream[:6]))+1
    assert n<=128
    top=bytes.fromhex("d750c7d5c329d326e3cc9f6834f2b8bf")
    top+=struct.pack("<4I9Q",2,n,len(stream[6]),6,len(codes),*(len(stream[j]) for j in (0,3,5,6,7)),0,0,0)
    for k in range(-1,5):
        name=b"selection" if k<0 else f"word_{k}".encode()
        reg=range(11) if k<0 else range(11+k*7,18+k*7)
        top+=packet(0,struct.pack("<II",len(name),len(reg))+name+array('I',(x|2**31 for x in reg)).tobytes())
    return top+packet(1,codes)+b"".join(packet(i+2,x.tobytes()) for i,x in enumerate(stream))+packet(10,b'')+packet(11,bytes(8))
def emit(m):
    ops=[];b=0
    def add(*a):ops.append(a)
    def cx(i,j):add(17,j) if i==128 else add(33,i,j)
    def erase(t,terms):
        nonlocal b
        add(80,t,b)
        for i,j in terms:
            if min(i,j)==128:add(128,b)
            elif max(i,j)==128 or i==j:add(144,min(i,j),b)
            else:add(160,i,j,b)
        b+=1
    def product(x,y,targets):
        # Turn two independent parities into pivot wires, write a product
        # through a reversible fan and restore both pivots.
        if not (x&~y&((1<<128)-1)):x,y=y,x
        i=next(bits(x&~y));j=next(bits(y))
        assert i<128 and j<128 and i!=j
        pre=[(k,i) for k in bits(x^(1<<i))]+[(k,j) for k in bits(y^(1<<j))]
        t=targets[0]
        pre.extend((t,k) for k in targets[1:])
        for a,c in pre:cx(a,c)
        add(49,i,j,t)
        for a,c in reversed(pre):cx(a,c)
    def fan(i,mask):
        for j in bits(mask):cx(i,(DATA+SIG)[j])
    for z in SIG:cx(z-1,z)
    L=m["L"];lw=m["loww"]
    def move_selector(inv):
        if L==7:return
        # q10 * (q9 XOR q6*q7*q8) is exactly the tail predicate a>=1472
        # on a<1840. On this domain the two OR terms never overlap under q10.
        p=lw[3];t,u=46,47
        gates=[]
        def swap(i,j):gates.extend([(33,i,j),(49,p,j,i),(33,i,j)])
        order=[4,5,6,7,8,9,10];want=[9,10,4,5,6,7,8]
        for j,z in enumerate(want):
            i=order.index(z)
            if i!=j:
                swap(4+i,4+j);order[i],order[j]=order[j],order[i]
        gates.extend([(49,p,8,9),(33,p,8)])
        if inv:ops.extend(reversed(gates))
        add(49,6,7,t);add(49,t,8,u)
        if inv:
            add(49,p,u,9)
            erase(p,[(10,9),(10,u)])
        else:
            cx(u,9);add(49,10,9,p);cx(u,9)
            add(49,p,u,9)
        erase(u,[(t,8)]);erase(t,[(6,7)])
        if not inv:ops.extend(gates)
    move_selector(False)
    l0=3 if L==7 else 4
    idx=np.arange(L+1)
    small=[vec(idx&1),vec(np.where(idx>=8,1,(idx>>1)&1)),vec(np.where(idx>=8,1,(idx>>2)&1))]
    if L==9:small.append(vec(idx>=8))
    for j,(a,c) in enumerate(m['lowpairs']):
        add(49,lw[a],lw[c],lw[l0+j])
        small.append(small[a]&small[c])
    system=span([(1<<(L+1))-1]+small)
    def low(y):
        return sum(1<<([128]+lw)[i] for i in bits(solve(system,y)))
    for j,r in enumerate(m['lores']):
        for i in bits(low(r)):cx(i,DATA[j])
    output=iter(m['highfans'])
    for j in m['base']:fan(j,next(output))
    for op,*v in m['events']:
        if op=='P':
            s,y,z,a,c=v
            product(a^low(y<<1),c^low(z<<1),[DATA[t] for t in bits(s)])
        elif op=='A':
            j,a,c,_=v
            product(a,c,[j]);fan(j,next(output))
        elif op=='C':cx(*v)
        elif op=='M':erase(*v)
        else:raise ValueError(op)
    assert next(output,None) is None
    for j,(a,c) in reversed(list(enumerate(m['lowpairs']))):
        erase(lw[l0+j],[(lw[a],lw[c])])
    move_selector(True)
    for z in SIG:cx(z-1,z)
    return encode(ops)
