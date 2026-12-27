# SPDX-License-Identifier: Apache-2.0
"""Successive carry lifting via short parity predictors. No per-input corrections."""
from core import *
from logic import plain
from functools import lru_cache
import json

def config(name):
    return json.loads((ROOT/'analysis'/(name+'.json')).read_text())

def packed(terms,bias,b,n):
    # Nonadjacent digits and a free carry-in slot on each new row.
    terms={int(i):int(a) for i,a in terms.items()}
    out=[];comp=1<<b
    for j in range(n):
        col=[]
        for i,k in list(terms.items()):
            if k&1:
                neg=k%4==3 and j+1<n
                col.append(i^(comp if neg else 0))
                bias-=int(neg)
                k+=1 if neg else -1
            terms[i]=k//2
        if bias&1:col.append(comp)
        bias//=2
        # Finish existing words first. New words get two independent low
        # signals, one represented by a change of basis on the carry wire.
        used=len(out)
        for k,m in enumerate(col[:used]):out[k][0][j]=m
        for k in range(used,len(col),2):
            row=[0]*n
            row[j]=col[k]
            out.append((row,col[k+1] if k+1<len(col) else 0))
    return out

def gauge(T,m,avoid=None):
    idx=[j for j in range(len(T)) if m>>j&1]
    if not idx:raise ValueError((T,m))
    p=next((i for i in idx if T[i]!=avoid),idx[0])
    seq=[('CX',T[j],T[p],None) for j in idx if j!=p]
    if m>>len(T):seq.append(('X',T[p],None))
    return p,seq

def subst(c,ops,T,cin):
    res=[];prev=None;undo=[]
    for o in ops:
        if o[0] in ('CBEG','CEND','BBEG','BEND','NEG'):
            res.extend(undo);undo=[];prev=None;res.append(o);continue
        nw=1 if o[0] in ('X','HMR','Z') else 2 if o[0] in ('CX','CZ') else 3
        qs=list(o[1:nw+1])
        virt=[w for w in qs if w<0]
        if virt:
            assert len(virt)==1
            q=virt[0]
            if q!=prev:
                res.extend(undo)
                ix,seq=gauge(T,-q,cin)
                w=T[ix];res.extend(seq);undo=seq[::-1];prev=q
            qs[qs.index(q)]=w
            assert len(set(qs))==len(qs),(o,T,cin,qs)
            o=(o[0],*qs,*o[nw+1:])
        res.append(o)
    res.extend(undo)
    return res

def addword(c,T,W,word,carry):
    b=len(T)
    if len(c.free)<=3 and len(W)>=7:
        from bank import basis,split
        lo=next(i for i,v in enumerate(word) if v)
        z=basis(T,[carry]+word[lo:])
        if z:
            seq,signals=z
            q,*ss=signals
            if split(ss,W[lo:],q,len(c.free)):
                c.ops.extend(seq)
                plus(c,ss,W[lo:],q)
                c.ops.extend(seq[::-1])
                return
    # If two carry wires cannot support the inverse schedule, the fallback is
    # a sum of independent controlled increments. Scope each parity as a CNOT frame.
    first=next(i for i,v in enumerate(word) if v)
    nf=len(W)-first
    miss=0 if carry not in (0,1<<b) or word[first]!=(1<<b) else 1
    if len(c.free)<2 or NW.plan(max(0,nf-2-miss),len(c.free))[0] is None:
        from narrow import monomial
        for bit,mask in [(first,carry)]+list(enumerate(word)):
            if not mask:continue
            if mask==1<<b:controls=[];moves=[]
            else:
                q,moves=gauge(T,mask);controls=[T[q]]
            c.ops.extend(moves)
            for k in range(len(W)-1,bit-1,-1):
                monomial(c,controls+W[bit:k],W[k],[w for w in T if w not in controls])
            c.ops.extend(moves[::-1])
        return
    if carry in (0,1<<b):frame=[];cin=ONE if carry else None
    else:
        p,frame=gauge(T,carry);cin=T[p]
        word=[z^(carry^(1<<p)) if z>>p&1 else z for z in word]
    src=[None if not m else ONE if m==1<<b else -m for m in word]
    if not any(src) and not cin and cin!=0:return
    lo=next(i for i,w in enumerate(src) if w is not None)
    src=src[lo:];win=W[lo:]
    c.ops.extend(frame)
    start=len(c.ops)
    assert len(c.free)>=2,(c.tags[-1],len(c.free),len(win))
    debts=NW.fwd(c,src,win,cin)
    c.ops[start:]=subst(c,c.ops[start:],T,cin)
    def inverse():
        c.flip(win)
        beg=len(c.ops)
        NW.game_add(c,src,win,cin,debts,len(c.free))
        c.ops[beg:]=subst(c,c.ops[beg:],T,cin)
        c.flip(win)
    c.install(start,inverse)
    c.ops.extend(frame[::-1])
    c.rows.append([c.tags[-1][1],list(win),src,cin,len(c.free),len(c.free),c.toffolis_exp(c.ops[start:]),c.toffolis_exp(c.rev(c.ops[start:]))])

def addpoly(c,T,W,terms,bias):
    for word,carry in packed(terms,bias,len(T),len(W)):
        addword(c,T,W,word,carry)

def low(c,P,spec):
    c.tag('HO_LOW')
    g=spec['g'];L=spec['L']
    assert g in (0,1)
    T=P[L-1:]
    discard=c.alloc(g+1)
    c0=c.alloc()[0]
    W=discard+P[:L-1]+[c0]
    terms={int(i):v for i,v in spec['terms'].items()}
    bias=spec['bias']
    addpoly(c,T,W,terms,bias)
    # Degree one and two of the lifted polynomial give the discarded bits.
    # A Boolean sum's bit 1 is its second elementary symmetric function.
    def raw(z):
        return bias+sum(v*((i&z).bit_count()&1) for i,v in terms.items())
    for k,q in enumerate(discard):
        D={}
        for mask in [0]+[1<<i for i in range(len(T))]+[(1<<i)|(1<<j) for i in range(len(T)) for j in range(i)]:
            v=raw(mask)>>k&1
            D[mask]=v^(sum(x for m,x in D.items() if not (m&~mask))&1)
        anf=[tuple(j for j in range(len(T)) if mask>>j&1) for mask,v in D.items() if v]
        c.erase_later(q,lambda:plain(c,q,T,anf))
    return c0

def evaluate(P,spec):
    L=spec['L'];T=P>>(L-1)
    raw=np.full(len(P),spec['bias'],dtype=np.int64)
    for i,a in spec['terms'].items():
        raw+=a*(np.bitwise_count((T&int(i)).astype(np.uint32))&1).astype(np.int64)
    return 2*P+((raw>>spec['g'])&~1)+(T&1)


def emit(c,P,spec):
    from high import adjust
    carry=low(c,P,spec)
    c.tag('HO_CARRY')
    return adjust(c,P,spec,carry)
