# SPDX-License-Identifier: Apache-2.0
"""Successive carry lifting via short parity predictors. No per-input corrections."""
from core import *
from logic import plain
from functools import lru_cache
import json

@lru_cache(None)
def balanced(items,bias,n):
    """Choose tied signed expansions by the price of all carry chains.
    In particular replace some 4-1 digits by 2+1 or their negatives.
    Include the complemented-input bias, which also occupies a column.
    """
    def schedule(flips):
        residual=list(items)
        B=bias;possible=[];cols=[];price=0;rows=0
        for j in range(n):
            col=[];nxt=[]
            for i,k in residual:
                if k&1:
                    neg=k%4==3 and j+1<n
                    if j+2<n and abs(k)%8==3:
                        possible.append((i,j))
                        if (i,j) in flips:neg=not neg
                    col.append((i,neg))
                    B-=int(neg)
                    k+=1 if neg else -1
                if k//2:nxt.append((i,k//2))
            residual=nxt
            if B&1:col.append((0,True))
            B//=2
            cols.append(col)
            extra=(max(0,len(col)-rows)+1)//2
            price+=extra*max(n-1-j,0)
            rows+=extra
        return (price,rows),possible,cols
    current=frozenset()
    val,possible,cols=schedule(current)
    # Explore single- and double-coordinate moves until the invoice
    # stabilizes. Distinct signed expansions implement the same polynomial.
    from itertools import combinations
    for _ in range(5):
        old=val;best=None
        for width in (1,2):
            for change in combinations(possible,width):
                v=current.symmetric_difference(change)
                score,q,z=schedule(v)
                if score<val:val=score;best=(v,q,z)
            if val<old:break
        if best is None:break
        current,possible,cols=best
    return tuple(tuple(col) for col in cols)

def packed(terms,bias,b,n,rng=None):
    out=[]
    for j,terms_in_col in enumerate(balanced(tuple((int(i),int(v)) for i,v in terms.items()),int(bias),n)):
        col=[i^(int(neg)<<b) for i,neg in terms_in_col]
        if rng is not None:rng.shuffle(col)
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
        if not virt and any(w in T for w in qs):
            res.extend(undo);undo=[];prev=None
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
    import random
    from bank import basis,split
    rng=random.Random(257)
    def viable(pair):
        word,cin=pair
        lo=next(i for i,v in enumerate(word) if v)
        if len(W)-lo<=7:return True
        z=basis(T,[cin]+word[lo:])
        if not z:return False
        seq,(q,*ss)=z
        return bool(split(ss,W[lo:],q,len(c.free)))
    for i in range(5000):
        rows=packed(terms,bias,len(T),len(W),rng if i else None)
        if len(c.free)>=3 or all(viable(k) for k in rows):break
    else:raise ValueError((len(c.free),len(W),len(T),rows))
    for word,carry in rows:addword(c,T,W,word,carry)

def low(c,P,spec):
    c.tag('HO_LOW')
    g=spec['g'];L=spec['L']
    assert g in (0,1,2) and spec['par']==1
    T=P[L-1:]
    discard=c.alloc(g)
    c0=c.alloc()[0]
    W=discard+P[:L-1]+[c0]
    terms={int(i):v for i,v in spec['terms'].items()}
    bias=spec['bias']
    from guard import accumulate
    accumulate(c,T,W,terms,bias)
    if g==2:
        i=len(c.ops)
        marks=[c.hmr(w) for w in discard]
        def rebuild():
            accumulate(c,T,discard,terms,bias,replay=True)
            for w,b in zip(discard,marks):c.z(w,b)
        c.install(i,rebuild)
        c.free_(discard)
        return c0
    # Degree one and two of the lifted polynomial give the discarded bits.
    # A Boolean sum's bit 1 is its second elementary symmetric function.
    def raw(z):
        return bias+sum(v*((i&z).bit_count()&1) for i,v in terms.items())
    for k,q in enumerate(discard,1):
        D={}
        for mask in [0]+[1<<i for i in range(len(T))]+[(1<<i)|(1<<j) for i in range(len(T)) for j in range(i)]:
            v=raw(mask)>>k&1
            D[mask]=v^(sum(x for m,x in D.items() if not (m&~mask))&1)
        anf=[tuple(j for j in range(len(T)) if mask>>j&1) for mask,v in D.items() if v]
        c.erase_later(q,lambda:plain(c,q,T,anf))
    return c0

def step(c,P,old,row):
    A,B,s=[row[k] for k in ['A','B','s']]
    c.tag('LIFT_'+str(A))
    nxt=c.alloc()[0]
    plus(c,[],P[A-1:B-1]+[nxt],old)
    # The output bit U_A is known after this increment. Remaining
    # adjustment q-c_A is even. Operate on columns A+1 .. B.
    W=P[A-s-1:A-1]+[old]
    high=P[B-1:]
    c.flip(W)
    addpoly(c,high,W+P[A:B-1]+[nxt],row['terms'],row['bias'])
    c.flip(W)
    addpoly(c,high,W,row['terms'],row['bias'])
    return nxt

def recreate(c,P,old,new,row,first):
    # To extract just the top bit of U - D - (P_A << s), compute
    # the whole sum and delete every top-target XOR from its inverse.
    A,B,s=[row[k] for k in ['A','B','s']]
    W=P[A-s-1:B-1]+[new]
    high=P[B-1:]
    if not first:c.cx(P[A-1],old)
    start=len(c.ops)
    c.flip(W)
    terms={int(i):v for i,v in row['terms'].items()}
    terms[1<<len(high)]=1<<s
    addpoly(c,high+[old],W,terms,row['bias'])
    c.flip(W)
    inv=c.rev(c.ops[start:])
    for o in inv:
        if o[0]=='X' and o[1]==new or o[0]=='CX' and o[2]==new or o[0]=='CCX' and o[3]==new:continue
        if o[0] in ('CZ','ANDC','ANDE','CANDC','CANDE'):assert new not in o[1:3]
        c.ops.append(o)
    if not first:c.cx(P[A-1],old)

def emit(c,P,spec):
    c0=low(c,P,spec)
    tags=[c0]
    for pre,post in spec['pred']:tags.append(step(c,P,tags[-1],pre))
    c.tag('LIFT_TOP')
    B=spec['pred'][-1][0]['B']
    # For -2 <= H < 3*2^(B-2), every negative carry has both
    # upper bits of U mod 2^B set, and no positive carry can have them.
    def direction():
        if spec['s'][0]==7 or spec['L']==7:
            for w in P[B:]:c.cx(P[B-1],w)
            c.ccx(P[B-2],P[B-3],P[B-1])
            for w in P[B:]:c.cx(P[B-1],w)
    direction()
    plus(c,[],P[B-1:],tags[-1])
    direction()
    c.cx(P[spec['L']-1],c0)
    for i in reversed(range(len(tags)-1)):
        c.tag('REC_'+str(spec['pred'][i][1]['B']))
        c.erase_later(tags[i+1],lambda:recreate(c,P,tags[i],tags[i+1],spec['pred'][i][1],i==0))
    return [c0]+P

def evaluate(P,spec):
    L=spec['L'];T=P>>(L-1)
    raw=np.full(len(P),spec['bias'],dtype=np.int64)
    for i,a in spec['terms'].items():
        raw+=a*(np.bitwise_count((T&int(i)).astype(np.uint32))&1).astype(np.int64)
    return 2*P+((raw>>spec['g'])&~1)+(T&1)

