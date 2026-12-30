"""Stream XOR-AND coefficient projections with a bounded bank of temporary products."""
from correction import *
from logic import evaluate, factors, plain

def cost_partition(n,lo):
    return (1<<lo)-1-lo+max(0,n-lo-1)

def groups(v):
    # Row-basis Gaussian decomposition. Every direction needs at most one
    # product with the current prefix, no matter how many outputs use it.
    basis={};combo=[]
    for j,w in enumerate(v):
        while w:
            k=w.bit_length()-1
            if k not in basis:basis[k]=[w,[]]
            m,x=basis[k];x.append(j);w^=m
    return list(basis.values())

def xag(c,x,y,vals,release=False,lo=None):
    """Compute XOR lookup or HMR-uncompute it with branch-complete signs."""
    n=len(x);assert len(vals)==1<<n
    if lo is None:
        lo=max(k for k in range(1,n+1) if cost_partition(n,k)<=len(c.free))
    assert 1<=lo<=n and cost_partition(n,lo)<=len(c.free)
    ms=[c.hmr(w) for w in y] if release else None
    mask=(1<<len(y))-1
    vs=[v&mask for v in anf(vals)]
    ls={1<<i:w for i,w in enumerate(x[:lo])};keep=[]
    for k in range(1,1<<lo):
        if k not in ls:
            b=k&-k
            a,z=ls[b],ls[k-b]
            ls[k]=c.and_compute(a,z)
            keep.append((a,z,ls[k]))
    low=[ls[i] for i in range(1,1<<lo)]
    def linear(w,pat):
        for i,z in enumerate(y):
            if pat>>i&1:
                if release:
                    if w is None:c.neg(ms[i])
                    else:c.z(w,ms[i])
                else:c.xor(z,ONE if w is None else w)
    linear(None,vs[0])
    for i,w in enumerate(low):linear(w,vs[i+1])
    def walk(k,s,t):
        base=k<<lo
        linear(s,vs[base])
        for pat,ids in groups(vs[base+1:base+(1<<lo)]):
            a=low[ids[0]]
            for j in ids[1:]:c.cx(low[j],a)
            targets=[w for i,w in enumerate(ms if release else y) if pat>>i&1]
            if release:
                for m in targets:c.cz(s,a,m)
            else:fan(c,targets,[s,a],[])
            for j in ids[1:]:c.cx(low[j],a)
        for i in range(t,n-lo):
            start=base+(1<<(i+lo))
            if not any(vs[start:]):continue
            u=c.and_compute(s,x[i+lo])
            walk(k+(1<<i),u,i+1)
            c.and_erase(s,x[i+lo],u)
    for i,w in enumerate(x[lo:]):walk(1<<i,w,i+1)
    for a,z,t in reversed(keep):c.and_erase(a,z,t)

def coeff(c,idx,G):
    mid=c.alloc(7)
    allbits=G[:3]+mid+G[10:]
    payload=T>>1
    at=len(c.ops)
    xag(c,idx,allbits,payload)
    c.install(at,lambda:xag(c,idx,allbits,payload,True))
    c.tag('T_ADD')
    plus(c,mid,G[3:])
    at=len(c.ops)
    xag(c,idx,mid,payload>>3,True)
    c.install(at,lambda:xag(c,idx,mid,payload>>3))
    c.free_(mid)

def patch_slope(c,idx,sl):
    # I=50,106 lie on one line over GF(2). Test that line once, then
    # apply the two constant output differences with a single selector.
    a=50;b=106
    i=((a^b)&(b^a)).bit_length()-1
    pivot=idx[i]
    addr=[w for w in idx if w!=pivot]
    fix=[w for j,w in enumerate(idx) if j!=i and ((a^b)>>j)&1]
    neg=[w for j,w in enumerate(idx) if j!=i and not ((a>>j)&1)]
    assert not (a>>i)&1
    for w in fix:c.cx(pivot,w)
    c.flip(neg)
    chain=[addr[0]]
    for w in addr[1:]:chain.append(c.and_compute(chain[-1],w))
    ctrl=chain[-1]
    for j in range(7):
        if (34^36)>>j&1:c.cx(ctrl,sl[j])
    fan(c,[w for j,w in enumerate(sl) if ((34^36)^(55^56))>>j&1],[ctrl,pivot],[])
    for j in range(len(addr)-1,0,-1):c.and_erase(chain[j-1],addr[j],chain[j])
    c.flip(neg)
    for w in fix:c.cx(pivot,w)

def slope(c,idx):
    # B>>1 = (I>>3)+(I>>2)+16+majority(I0,I1,I2), excluding the two patches.
    sl=c.alloc(7);at=len(c.ops)
    for i,w in enumerate(idx[3:]):c.cx(w,sl[i])
    c.x(sl[4]);c.cx(idx[7],sl[5])
    x,y,z=idx[:3]
    c.cx(z,x);c.cx(z,y);cin=c.and_compute(x,y);c.cx(z,cin);c.cx(z,y);c.cx(z,x)
    NW.hybrid_add(c,idx[2:],sl,cin,{},len(c.free))
    c.cx(z,x);c.cx(z,y);c.cx(z,cin);c.and_erase(x,y,cin);c.cx(z,y);c.cx(z,x)
    patch_slope(c,idx,sl)
    return sl,c.mirror(c.ops[at:])

def digit(c,sl,k,j,size):
    # Two adjacent signed partial rows have one branch bit L and one sign.
    # m-C has len(m) signed bits, available by flipping the sign of m.
    # W = m-C + L*(2*(m-C)+1). b is the carry-in of the paired addition.
    m=sl[3-j:];e,s=k[j:j+2]
    c.xor(e,ONE,s);c.x(m[-1])
    w=c.alloc(min(len(m)+2,size))
    c.xor(w[0],m[0],e)
    c.and_compute(m[0],e,w[1])
    for i in range(1,len(w)):
        h=m[min(i,len(m)-1)]
        b=m[min(i-1,len(m)-1)]
        t=c.and_compute(b,e)
        if i+1<len(w):
            c.cx(w[i],h);c.cx(w[i],t)
            c.and_compute(h,t,w[i+1])
            c.cx(w[i],w[i+1])
            c.cx(w[i],t);c.cx(w[i],h)
        c.xor(w[i],t,h)
        c.and_erase(b,e,t)
    c.x(m[-1]);c.xor(e,ONE,s)
    return w

def add_pair(c,G,k,sl,j,fix=False):
    at=len(c.ops);w=digit(c,sl,k,j,len(G));undo=c.mirror(c.ops[at:])
    src=w+[w[-1]]*(len(G)-len(w))
    # Add W+b in the complement frame for a positive signed contribution.
    for q in G:c.xor(q,ONE,k[j+1])
    if fix:NW.hybrid_add(c,src,G,sl[2-j],{},len(c.free))
    elif NW.plan(len(G)-2,len(c.free))[0] is not None:plus(c,src,G,sl[2-j])
    else:
        # Leave space for the reverse sweep by borrowing the upper source
        # digits and correcting sign extension only above the split.
        n=len(w);aux=dirty(c,G+w+[sl[2-j]],len(G)-n)
        NW.hybrid_add(c,w+aux,G,sl[2-j],{},len(c.free))
        c.flip(G[n:])
        NW.hybrid_add(c,aux,G[n:],w[-1],{},len(c.free))
        c.flip(G[n:])
    for q in G:c.xor(q,ONE,k[j+1])
    c.ops.extend(undo);c.free_(w)

def restore_upper(c,P,ext):
    c.tag('LIFT_ADD')
    add_mod(c,ext,P[7:])
    c.tag('LIFT_RESTORE')
    at=len(c.ops);flags=[c.hmr(w) for w in ext[1:]]
    def recover():
        a=P[12:18]
        for w in a:c.cx(P[-1],w)
        xag(c,a+[P[6],ext[0]],ext[1:],complete(carry_data(True)))
        for w in a:c.cx(P[-1],w)
        for w,m in zip(ext[1:],flags):c.z(w,m)
    c.install(at,recover)
    c.free_(ext[1:]);c.cx(P[7],ext[0])
    return [ext[0]]+P

def build_stream(c,P):
    idx=P[11:];k=P[7:11]
    c.tag('T_STREAM')
    frac=c.alloc(3);ext=c.alloc(4)
    G=frac+P[:7]+ext
    c.x(P[-1])
    coeff(c,idx,G)
    c.tag('ROUND')
    c.x(k[0]);plus(c,[k[0]],G[2:]);c.x(k[0])
    c.tag('SLOPE')
    sl,uncompute=slope(c,idx)
    for j in (0,2):
        c.tag('PAIR'+str(j))
        add_pair(c,G,k,sl,j)
    c.tag('FRACTION_RESTORE')
    at=len(c.ops)
    debts=[c.hmr(w)for w in frac]
    def repair():
        xag(c,idx,frac,T>>1)
        c.xor(frac[2],ONE,k[0])
        for j in (0,2):add_pair(c,frac,k,sl,j,True)
        for w,m in zip(frac,debts):c.z(w,m)
    c.install(at,repair)
    c.tag('SLOPE_DROP')
    c.ops.extend(uncompute);c.free_(sl)
    c.free_(frac);c.x(P[-1])
    return restore_upper(c,P,ext)

def keep(c,P,hold_mid=True,hold_slope=True):
    """Keep the live remainder across MAIN rather than measure and rebuild it."""
    idx=P[11:];k=P[7:11]
    c.tag('T_STREAM')
    frac=c.alloc(3);ext=c.alloc(4)
    G=frac+P[:7]+ext
    c.x(P[-1])
    if hold_mid:
        mid=c.alloc(7)
        fields=frac+mid+ext
        at=len(c.ops)
        xag(c,idx,fields,T>>1)
        c.install(at,lambda:xag(c,idx,fields,T>>1,True))
        c.tag('T_ADD')
        plus(c,mid,G[3:])
    else:coeff(c,idx,G)
    c.tag('ROUND')
    c.x(k[0]);plus(c,[k[0]],G[2:]);c.x(k[0])
    c.tag('SLOPE')
    sl,uncompute=slope(c,idx)
    for j in (0,2):
        c.tag('PAIR'+str(j))
        add_pair(c,G,k,sl,j)
    c.tag('LIFT')
    if not hold_slope:
        c.ops.extend(uncompute);c.free_(sl)
    c.x(P[-1])
    add_mod(c,ext,P[7:])
    c.cx(P[7],ext[0])
    return [ext[0]]+P

