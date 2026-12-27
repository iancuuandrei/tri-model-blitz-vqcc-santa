# SPDX-License-Identifier: Apache-2.0
"""Compile parity words at the low cut and a reversible carry lift across that cut."""
from functools import lru_cache
from core import *
from affine import from_config, classify
from prefix import anf
from logic import plain
from endpoint import mcx
from bm import dirty
from h1 import fold
from products import specs,xag,low_carry

def emit_anf(c,inputs,target,terms,borrow):
    """Factor maximal quadratic subforms under common higher-degree controls."""
    def work(rows,control=None):
        small=[g for g in rows if len(g)<=2]
        todo=[g for g in rows if len(g)>2]
        if small:
            if control is None:
                plain(c,target,inputs,small)
            elif c.free:
                z=c.alloc()[0]
                plain(c,z,inputs,small)
                c.ccx(control,z,target)
                m=c.hmr(z)
                plain(c,None,inputs,small,phase=m)
                c.free_([z])
            else:
                for g in small:mcx(c,[control]+[inputs[j] for j in g],target,borrow)
        while todo:
            i=max(range(len(inputs)),key=lambda i:sum(i in g for g in todo))
            more=[tuple(j for j in g if j!=i) for g in todo if i in g]
            todo=[g for g in todo if i not in g]
            if control is None:work(more,inputs[i])
            elif c.free:
                z=c.and_compute(control,inputs[i])
                work(more,z)
                c.and_erase(control,inputs[i],z)
            else:
                for g in more:mcx(c,[control,inputs[i]]+[inputs[j] for j in g],target,borrow)
    work(terms)

def function(table,n,idx):
    spec=np.flatnonzero(table!=-99)
    terms=anf([spec>>j&1 for j in range(n)],table[spec]>>idx&1,n)
    assert terms is not None
    return terms

def weights(coef,bias,n):
    # Nonadjacent signed expansion. A negative bit uses the complemented
    # parity and subtracts one unit from the constant. Bit zero also has
    # a free adder carry-in slot. Assign it before extending the next word.
    def mask(t):
        return sum(1<<(12-j) for j in t) ^ ((sum(j!=1 for j in t)&1)<<12)
    coeff={mask(t):a for t,a in coef.items()}
    rest=(-bias)%(1<<n)
    cols=[]
    for j in range(n):
        col=[]
        for key,w in list(coeff.items()):
            if w&1:
                neg=w%4==3 and j+1<n
                col.append(key^(int(neg)<<12))
                rest-=int(neg)
                w+=1 if neg else -1
            coeff[key]=w//2
        if rest&1:col.append(4096)
        rest//=2
        cols.append(col)
    rows=[]
    for j,col in enumerate(cols):
        used=len(rows)
        for i,m in enumerate(col[:used]):rows[i][0][j]=m
        fresh=col[used:]
        for i in range(0,len(fresh),2):
            word=[0]*n
            word[j]=fresh[i]
            rows.append((word,fresh[i+1] if i+1<len(fresh) else 0))
    return rows

def gauge(c,T,mask):
    p=(mask&-mask).bit_length()-1
    seq=[('CX',T[j],T[p],None) for j in range(12) if (mask>>j)&1 and j!=p]
    if mask>>12:seq.append(('X',T[p],None))
    return p,seq

def packed_row(c,T,L,word,carry):
    # Put an arbitrary affine carry on one of its original inputs. All
    # other operand bits then use the corresponding new linear basis.
    if carry in (0,4096):
        frame=[]
        cin=ONE if carry else None
    else:
        p,frame=gauge(c,T,carry)
        cin=T[p]
        word=[z^(carry^(1<<p)) if z>>p&1 else z for z in word]
    c.ops.extend(frame)
    src=[None if not m else ONE if m==4096 else -m for m in word]
    lo=next(i for i,w in enumerate(src) if w is not None)
    win=L[lo:]
    c.flip(win)
    start=len(c.ops)
    k=len(c.blocks)
    plus(c,src[lo:],win,cin)
    c.ops[start:]=substitute(c,c.ops[start:],T,cin)
    if k in c.blocks:c.blocks[k]=substitute(c,c.blocks[k],T,cin)
    c.flip(win)
    c.ops.extend(reversed(frame))

def substitute(c,ops,T,cin):
    out=[]
    prev=None
    def close():
        if prev is not None:out.extend(undo)
    for o in ops:
        if o[0] in ('CBEG','CEND','BBEG','BEND','NEG'):
            close();prev=None;out.append(o);continue
        nw=1 if o[0] in ('X','HMR','Z') else 2 if o[0] in ('CX','CZ') else 3
        qs=list(o[1:nw+1])
        virt=[w for w in qs if w<0]
        if virt:
            assert len(virt)==1
            q=virt[0]
            if q!=prev:
                close()
                bit,seq=gauge(c,T,-q)
                w=T[bit]
                if w==cin and ((-q)&4095).bit_count()>1:
                    pivot=next(j for j in range(12) if j!=bit and (-q)>>j&1)
                    w=T[pivot]
                    seq=[('CX',T[j],w,None) for j in range(12) if j!=pivot and (-q)>>j&1]
                    if (-q)>>12:seq.append(('X',w,None))
                out.extend(seq);undo=c.mirror(seq);prev=q
            qs[qs.index(q)]=w
            o=(o[0],*qs,*o[nw+1:])
        out.append(o)
    close()
    return out

@lru_cache(None)
def tables(config):
    co,h=from_config(config)
    assert config[1]==1
    bits=classify(h,2,4,0)
    bit1=classify(h,1,6,1,False)
    assert bits is not None and bit1 is not None
    assert h.min()>=-256 and h.max()<=13*256
    # Full-domain proof, including inputs not in the actual quotient alphabet.
    P=np.arange(-262144,262144)
    T=P>>7;U=2*P+h[T+2048]
    keep=(U>=-524288)&(U<524288)
    U=U[keep];T=T[keep]
    a=(U>>8)-T
    for v in (T,U>>8):
        s=(v^(v>>15))>>7
        assert np.all(bits[(s<<2)|(a&3)]==a>>2)
    s=((U>>8)^(U>>23))>>5
    assert np.all(bit1[(s<<2)|((U>>6)&2)|(a&1)]==a>>1)
    # Rebuilding the high operands occurs before the negative fixup.
    tm=(T+(a&15)+2048)%4096-2048
    for v in [tm,U>>8]:
        mag=v^(v>>15)
        assert np.all(((a&2!=0)&(mag<512))==(a<0))
        assert np.all(bits[((mag>>7)<<2)|(a&3)]==a>>2)
    assert np.all((U^T)&1==0)
    assert np.all((a>=-1)&(a<=13))
    t=np.arange(-2048,2048)
    raw=np.full(len(t),config[5],np.int64)
    for g,v in co.items():
        raw-=v*np.bitwise_xor.reduce([(t<0).astype(np.int64) if j==1 else (~t>>(12-j))&1 for j in g])
    lost=[anf([(t>>j)&1 for j in range(12)],(raw>>i)&1,2) for i in range(2)]
    assert all(p is not None for p in lost)
    return [function(bits,6,i) for i in (0,1)],function(bit1,8,0),lost,bool(h.min()<0)

def correct(c,T,target,kind,config):
    """One product of parity checks. The index sign bit is inverted."""
    l,r=config[6:]
    assert (l,r)==(3584,2263)
    a,b=T[9],T[0]
    c.xor(a,T[10],T[11],ONE)
    c.xor(b,T[1],T[2],T[4],T[6],T[7],T[11],ONE)
    kind(a,b,target)
    c.xor(b,T[1],T[2],T[4],T[6],T[7],T[11],ONE)
    c.xor(a,T[10],T[11],ONE)

def emit(c,P,v,config):
    config=tuple(config)
    highfun,lowfun,lost,negative=tables(config)
    T=P[7:]
    c.tag('PACKED')
    co,h=from_config(config)
    guard,slot,r0,r1=c.alloc(4)
    L=[guard,slot]+P[:7]+[r0,r1]
    trim=len(config)>6
    from guard import accumulate
    assert trim
    accumulate(c,T,L,weights(co,config[5]-1,len(L)),correct,packed_row,config)
    # The discarded two low bits of an integer sum of parities have
    # degree at most two. Never measure a data-dependent output directly.
    for q,formula in zip([guard,slot],lost):
        def repair():
            plain(c,q,T,formula)
            if trim and q==guard:
                correct(c,T,q,c.ccx,config)
            elif trim:
                # The low two bits of raw-g are raw0 XOR g and
                # raw1 XOR (g AND NOT raw0). The guard is rebuilt later.
                assert lost[0]==[(7,),(11,)]
                tmp=c.alloc()[0]
                correct(c,T,tmp,c.and_compute,config)
                c.xor(T[7],ONE,T[11])
                c.ccx(tmp,T[7],q)
                c.xor(T[7],ONE,T[11])
                correct(c,T,tmp,c.and_erase,config)
        c.erase_later(q,repair)
    c.tag('PACK_LIFT')
    high=c.alloc(2)
    def populate():
        args=[r0,r1]+fold(c,T,4)
        for out,p in zip(high,specs()[:2]):
            xag(c,args,out,p)
        fold(c,T,4)
    start=len(c.ops)
    populate()
    c.install(start,populate)
    plus(c,[r0,r1]+high,T)
    start=len(c.ops)
    marks=[c.hmr(w) for w in high]
    def restore():
        populate()
        for w,m in zip(high,marks):c.z(w,m)
    c.install(start,restore)
    c.free_(high)
    if negative:
        # A negative carry is -1. After adding its four-bit residue,
        # only that case has r1 set inside the central 1024-word band.
        # Correct it after dropping high, to use four clean adder wires.
        neg=c.alloc()[0]
        def predicate():
            a,b=fold(c,T,2)
            c.x(a);c.x(b)
            t=c.and_compute(a,b)
            c.ccx(t,r1,neg)
            c.and_erase(a,b,t)
            c.x(a);c.x(b)
            fold(c,T,2)
        start=len(c.ops)
        predicate()
        c.install(start,predicate)
        c.flip(T[4:])
        plus(c,[],T[4:],neg)
        c.flip(T[4:])
        c.erase_later(neg,predicate)
    c.tag('PACK_C1')
    def repair_c1():
        args=[r0,P[6]]+fold(c,T,6)
        low_carry(c,args,r1)
        fold(c,T,6)
    c.erase_later(r1,repair_c1)
    # Change the carry parity to the entry T low bit in place.
    c.cx(T[0],r0)
    return [r0]+P
