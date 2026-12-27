# SPDX-License-Identifier: Apache-2.0
"""Normalization and signed high correction for 32-35 physical wires."""
from core import *
import bm, h1, front, carry
from functions import fill,mcx
from functools import lru_cache

def compact_norm(c,X):
    # All ten thermometer bits remain data. The butterfly forms its
    # selectors in place. The final thermometer AND borrows a low x bit.
    P=[None]+c.alloc(10)
    c.xor(P[1],ONE,X[20],X[21])
    for j in range(2,11):
        a,b=X[23-2*j],X[22-2*j]
        c.flip([a,b])
        mcx(c,[P[j-1],a,b],P[j],X[:1])
        c.flip([a,b])
    for _,a,b,terms in norm_root.NET11:
        h,*rest=[P[k] if k else ONE for k in terms]
        assert isinstance(h,int)
        c.xor(h,*rest)
        for j in range(2):c.cswap(h,X[2*a+j],X[2*b+j])
        c.xor(h,*rest)
    return norm_root._erase_excess_P(c,P)

def start(c):
    X=list(range(22))
    c.tag('NORM')
    F=(norm_root.st_norm if c.cap>=34 else compact_norm)(c,X)
    c.tag('ROOT')
    root.st_root(c,X,7)
    c.tag('CENTRE')
    root.st_centre(c,X,7)
    return F,X[:15],X[15:]

def full(c,src,tgt,cin=None):
    """Variable operands and a wire carry. May be used in a mirrored block."""
    assert isinstance(cin,int) and len(src)>=len(tgt)-1
    if len(c.free)>=2:
        carry.add(c,src,tgt,cin)
    else:bm.dirty(c,src,tgt,cin)

def padded(c,src,tgt,pool,one=False):
    """Compute tgt += src + one using borrowed high bits and one constant."""
    n=len(tgt)
    extra=max(0,n-len(src)-1)
    ext=pool[:extra]
    assert len(ext)==extra
    z=c.alloc()[0]
    if one:c.x(z)
    full(c,src+ext,tgt,z)
    if one:c.x(z)
    if extra:
        hi=tgt[len(src):]
        c.flip(hi);full(c,ext,hi,z);c.flip(hi)
    c.free_([z])

def register_add(c,src,tgt,alias=False):
    """No clean wires. The i-th carry is XORed into source i.
    If alias=True, source zero holds a carry-in and has value zero
    for the summand. All higher source bits are ordinary data.
    """
    n=len(tgt)
    assert len(src)==n-1 and n>=3
    for i in range(int(alias),n-1):c.cx(src[i],tgt[i])
    c.cx(src[-1],tgt[-1])
    for i in reversed(range(int(alias),n-2)):c.cx(src[i],src[i+1])
    for i in range(n-1):
        c.ccx(src[i],tgt[i],src[i+1] if i<n-2 else tgt[-1])
    for i in reversed(range(n-1)):
        c.cx(src[i],tgt[i])
        if i:c.ccx(src[i-1],tgt[i-1],src[i])
    for i in range(int(alias),n-2):c.cx(src[i],src[i+1])
    for i in range(int(alias),n-1):c.cx(src[i],tgt[i])

def bump(c,w,word,pool):
    # Two additions cancel an arbitrary borrowed word.
    if len(word)==1:c.cx(w,word[0]);return
    if not c.free:
        if len(word)<3:
            for i in reversed(range(len(word))):mcx(c,[w]+word[:i],word[i],pool)
            return
        ext=pool[:len(word)-1]
        bm.dirty(c,ext,word,w)
        c.flip(word);register_add(c,ext,word);c.flip(word)
        return
    z=c.alloc()[0]
    ext=pool[:len(word)-1]
    full(c,ext,word,w)
    c.flip(word);full(c,ext,word,z);c.flip(word)
    c.free_([z])

def square(c,T,L,v):
    # After the first row the original low bit of T has no other
    # consumer. It occurs once in the accumulator parity. Park it
    # reversibly there and reclaim that physical wire until row six.
    Z=[None]+T[::-1]
    c.flip(T[:-1])
    def parity(last):
        c.cx(L[0],T[0])
        if min(5,last)&1:c.x(T[0])
        for j in range(1,last+1):
            c.cx(Z[j],T[0])
            if j>1:c.cx(Z[13-j],T[0])
        # T[:-1] is inverted for square terms. Return to the ordinary
        # frame momentarily for the magnitude's parity.
        c.flip(T[-4:-1])
        d,b,a=h1.fold(c,T,3)
        c.cx(a,d);c.ccx(b,d,T[0]);c.cx(a,d);c.cx(a,T[0])
        h1.fold(c,T,3);c.flip(T[-4:-1])
    use=c.cap>=33
    for i in range(1,7):
        rowbits=[Z[j] for j in range(13-i,i,-1)]
        for t in rowbits:c.cx(Z[i],t)
        c.flip(L)
        if len(c.free)>=3 or (len(c.free)>=2 and len(rowbits)>=len(L)-2):
            carry.add(c,rowbits,L,ONE if i<=5 else None)
        else:
            padded(c,rowbits,L,v+T[1:3],i<=5)
        c.flip(L)
        for t in rowbits:c.cx(Z[i],t)
        if use and i==1:
            parity(1);c.free_([T[0]])
    if use:
        c.reclaim([T[0]]);parity(6)
    c.flip(T[:-1])

def cube_fold(c,T,L,v):
    # The low magnitude is mux(b,d,a). A controlled exchange puts
    # the selected digit in a, so the duplicate is a clean carry.
    d,b,a=h1.fold(c,T,3)
    s=T[-1]
    c.cswap(b,a,d)
    c.cx(a,L[0]);c.cx(L[0],a)
    c.free_([a])
    for w in L[1:]:c.cx(s,w)
    ext=v[:len(L)-4]
    z=c.alloc()[0]
    c.flip(L[3:]);full(c,ext,L[3:],z);c.flip(L[3:])
    c.free_([z])
    q=c.and_compute(L[0],d)
    r=c.and_compute(d,b)
    z=c.and_compute(s,L[0])
    full(c,[q,r]+ext,L[1:],z)
    c.and_erase(s,L[0],z);c.and_erase(d,b,r);c.and_erase(L[0],d,q)
    for w in L[1:]:c.cx(s,w)
    c.reclaim([a]);c.cx(L[0],a);c.cswap(b,a,d)
    h1.fold(c,T,3)

def cube32(c,T,L,v):
    # L[0] starts clean. Add the magnitude from three folded products
    # through separate controlled increments in the signed frame.
    d,b,a=h1.fold(c,T,3)
    s=T[-1]
    c.cx(a,d); c.ccx(b,d,L[0]);c.cx(a,d);c.cx(a,L[0])
    for t in L[1:]:c.cx(s,t)
    for shift,x,y in [(1,s,L[0]),(1,a,d),(2,a,b)]:
        w=c.and_compute(x,y)
        bump(c,w,L[shift:],v+T[:5])
        c.and_erase(x,y,w)
    for t in L[1:]:c.cx(s,t)
    h1.fold(c,T,3)

@lru_cache(None)
def lift_tables():
    P=np.arange(-262144,262144)
    T=P>>7
    U=2*P+h1.correction()[T+2048]
    ok=(U<524288)&(U>=-524288)
    T,U=T[ok],U[ok]
    C=(U>>8)-T
    # Powers are applied high bits first. Negative C=-1 uses an initial
    # decrement in the signed representation. Check each cut separately.
    W=T.copy()
    specs=[]
    for j in [3,2,1]:
        val=((C>>j)&1)
        if j==3:
            for j2,sign in [(3,1),(3,-1)]:
                val=(C>=8).astype(int) if sign>0 else (C<0).astype(int)
                specs.append((j2,sign,W.copy(),val))
                W=W+sign*(val<<j2)
        else:
            specs.append((j,1,W.copy(),val))
            W=W+(val<<j)
    assert np.all(W+(C&1)==T+C)
    tables=[]
    for j,sign,Q,B in specs:
        for h in range(5,11):
            idx1=((Q^(Q>>15))>>(11-h))<<2|((U>>6)&2)|(C&1)
            idx2=(((Q+sign*(B<<j))^((Q+sign*(B<<j))>>15))>>(11-h))<<2|((U>>6)&2)|(C&1)
            if np.max(idx1)>=4<<h or np.max(idx2)>=4<<h:continue
            tab=np.full(4<<h,-1)
            tab[idx1]=B;tab[idx2]=B
            if np.all(tab[idx1]==B) and np.all(tab[idx2]==B):break
        else:raise ValueError(('unstable lift',j,sign))
        tables.append((j,sign,h,tuple(map(int,tab))))
    return tables

def onecarry(c,T,L,lo,v):
    # Slot is a copy of the old T low bit. All increments except the last
    # leave that bit unchanged. Coalesce the duplicate for scratch.
    slot=L[0]
    c.cx(T[0],slot);c.free_([slot])
    for j,sign,h,tab in lift_tables():
        w=c.alloc()[0]
        def predicate():
            xx=[lo,L[7]]+h1.fold(c,T,h)
            fill(c,w,xx,tab,v+L[1:6])
            h1.fold(c,T,h)
        predicate()
        if sign<0:c.flip(T[j:])
        bump(c,w,T[j:],v+L[1:7])
        if sign<0:c.flip(T[j:])
        predicate()
        c.free_([w])
    bump(c,lo,T,v+L[1:7])
    c.reclaim([slot])
    c.xor(slot,T[0],lo)

def signed_lift(c,T,L,carrybits,v):
    slot=L[0]
    c.cx(T[0],slot);c.free_([slot])
    hi=c.alloc(2)
    if len(c.free)>=2:
        def populate():h1.upper(c,T,carrybits,hi)
    else:
        def populate():
            q=h1.tables()[1]
            for j,w in enumerate(hi):
                tab=tuple(int((x+1)>>j&1) if x!=-99 else -1 for x in q)
                fill(c,w,carrybits+h1.fold(c,T,3),tab,v)
                h1.fold(c,T,3)
    populate()
    if len(c.free)>=3:
        carry.add(c,carrybits+hi,T)
        c.flip(T[2:]);carry.add(c,[ONE],T[2:]);c.flip(T[2:])
    elif not c.free:
        c.flip(T[2:])
        register_add(c,[T[2]]+v,T[3:],True)
        c.x(T[2]);c.flip(T[2:])
        register_add(c,carrybits+hi+v,T)
    else:
        # Two extended words share the same borrowed suffix.
        # (C+4 + 16*V) - (4 + 16*V) = C, so both the lift
        # bias and the extension cancel in just one subtraction.
        c.flip(T[2:])
        carry.add(c,[ONE,None]+v,T[2:])
        c.flip(T[2:])
        carry.add(c,carrybits+hi+v,T)
    start=len(c.ops)
    b=[c.hmr(w) for w in hi]
    def undo():
        populate()
        for w,m in zip(hi,b):c.z(w,m)
    c.install(start,undo)
    c.free_(hi)
    c.reclaim([slot])
    c.xor(slot,T[0],carrybits[0])
    def recover():
        t=h1.tables()[0]
        tab=tuple(int(x&1) if x!=-99 else -1 for x in t)
        z=h1.fold(c,T,5)
        if len(c.free)>=3:
            from reduce import grouped
            grouped(c,[carrybits[0],L[7]]+z,carrybits[1])
        else:fill(c,carrybits[1],[carrybits[0],L[7]]+z,tab,v)
        h1.fold(c,T,5)
    c.erase_later(carrybits[1],recover)
    c.xor(carrybits[0],slot,T[0])
    c.free_([carrybits[0]])

def correction(c,P,v):
    c.tag('H1')
    T=P[7:]
    slot=c.alloc()[0]
    L=[slot]+P[:7]
    carrybits=c.alloc(1 if c.cap==32 else 2)
    vec=L+carrybits
    if len(c.free)>=2:cube_fold(c,T,vec,v)
    else:cube32(c,T,vec,v)
    square(c,T,vec,v)
    d,b,a=h1.fold(c,T,3)
    c.cx(a,d);c.ccx(b,d,slot);c.cx(a,d);c.cx(a,slot)
    h1.fold(c,T,3)
    c.cx(T[0],slot)
    Z=[None]+T[::-1]
    for i in range(1,7):c.xor(slot,Z[i],Z[13-i])
    c.tag('H1_LIFT')
    if len(carrybits)==1:
        onecarry(c,T,L,carrybits[0],v)
        c.xor(carrybits[0],slot,T[0]);c.free_(carrybits)
    else:signed_lift(c,T,L,carrybits,v)
    return L+T

