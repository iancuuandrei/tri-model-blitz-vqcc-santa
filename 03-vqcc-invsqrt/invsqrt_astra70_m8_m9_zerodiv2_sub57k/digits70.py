# SPDX-License-Identifier: Apache-2.0
"""Astra #70 digit recurrences, including the direct squared-divisor stream.
Uses the #56 Apache-2.0 Tape/adder kit. See kit/NOTICE and kit/LICENSE.
"""
from core import *
from functools import lru_cache
import prefix,logic
old_plan=NW.plan
@lru_cache(None)
def plan(L,C):
    moves,cost=old_plan(L,C)
    if moves is not None or C<4 or L>22:return moves,cost
    # Extra static schedule for long all-constant runs. Inside a section
    # retain its first anchor. Ghost intermediate checkpoints on the way up.
    # A missing lower checkpoint is replayed only on the active outcomes.
    for cut in (9,10,11,8,7):
        if cut>=L:continue
        mv=[]
        for a,b,w in [(0,cut,C),(cut,L,C-1)]:
            cur=a
            while cur<b:
                n=min(b-cur,w-1)
                mv.extend(('place',j) for j in range(cur+1,cur+n+1))
                if cur+n==L:mv.append(('top',))
                mv.extend(('remove',j) for j in range(cur+n-1,cur,-1))
                if cur+n==L:mv.append(('ghost',L)) if n>1 else mv.append(('remove',L))
                if cur!=a:mv.append(('ghost',cur))
                cur+=n
        mv.append(('ghost',cut))
        try:cost=NW.run_moves(L,C,mv)
        except AssertionError:continue
        if cost is not None:return tuple(mv),cost
    return None,float('inf')
NW.plan=plan

def dirty_split(c,src,tgt,cin):
    # A dirty line d is borrowed across the two half-word additions.
    # First make the carry t and d XOR t.  Using the d-dependent
    # complement frame adds (-1)^d (d XOR t), after which adding d
    # gives t. The low sum is replayed to leave the dirty line intact.
    n=len(tgt);p=(n-1)//2
    dirty=next(i for i in range(c.cap) if i not in set(tgt+src+[cin]+c.free))
    lo,hi=tgt[:p],tgt[p:];low=lo+[dirty]
    for w in hi:c.cx(dirty,w)
    add(c,src[:p],low,cin)
    add(c,[],hi,dirty)
    c.flip(low);add(c,src[:p],low,cin);c.flip(low)
    for w in hi:c.cx(dirty,w)
    add(c,src[p:],hi,dirty)
    add(c,src[:p],lo,cin)

def add(c,src,tgt,cin=None,back=False):
    if not tgt:return
    while src and src[0] is None and cin is None:
        src=src[1:];tgt=tgt[1:]
        if not tgt:return
    if back:
        if len(tgt)<=len(c.free)+1:A.add_gidney(c,src,tgt,cin)
        else:NW.game_add(c,src,tgt,cin,{},len(c.free))
    elif len(tgt)>6 and not NW.feasible(src,tgt,cin,len(c.free)):
        dirty_split(c,src,tgt,cin)
    else:
        plus(c,src,tgt,cin)

def finish(c,R,out,step,neg):
    # The low guard band starts at zero. Rebuild only this band for the
    # inverse, as the sign history survives the forward computation.
    low=R[:-out];hist=R[-out:][::-1]
    if low:
        i=len(c.ops)
        debt=[c.hmr(w) for w in low];c.free_(low)
        def rebuild():
            c.reclaim(low)
            for j in range(out-1):step(j,hist[j],low,True)
            for bit,w in zip(debt,low):c.z(w,bit)
        c.install(i,rebuild)
    if neg:c.x(hist[0])
    else:c.flip(hist[1:])
    return hist[::-1]

def cont(c,delta,v,s):
    assert s.r1 in (1,3)
    m=s.m;b=9-m;out=s.f+b+1;g=s.g1
    c.tag('DIV1_CR')
    R=c.alloc(g)+delta
    bits={b:ONE,b+m+1:ONE}
    bits.update({i+b+1:w for i,w in enumerate(v)})
    hist=R[-out:][::-1]
    def step(j,a,tgt,back=False):
        l=b-1-j;e=2*l+g
        lo=max(0,e);win=tgt[lo:]
        if not win:return
        src=[];neg=[];cp=None
        def digit(k):
            # current B has a fixed one at l+1 followed by complemented signs
            if k==l+1:return ONE
            if k<=l:return None
            if k>b:return bits.get(k)
            w=hist[b-k];neg.append(w)
            return w
        if e>=0:
            cp=c.alloc()[0];c.cx(a,cp);c.x(cp)
            src=[ONE,a,cp]+[digit(k-g-l-1) for k in range(e+3,len(tgt))]
            cin=None
        else:
            src=[digit(k-g-l-1) for k in range(len(tgt))]
            cin=a if e in (-3,-4) else digit(-g-l-2)
        mux=s.r1==3 and e<-4
        if mux:
            x,y=digit(-g-l-3),cin
            ref=hist[b-1+(g+3)//2]
            assert x!=ONE and y!=ONE and g==5
        A.frame(c,a,win);c.flip(neg)
        if mux:
            flip=ONE if ref in neg else None
            c.xor(a,x,ref,flip)
            add(c,[x]+src,[y]+win,a,back)
            c.xor(a,x,ref,flip);c.xor(y,a,ref,flip)
        else:add(c,src,win,cin,back)
        c.flip(neg);A.frame(c,a,win)
        if cp is not None:
            c.x(cp);c.cx(a,cp);c.free_([cp])
    for j in range(out-1):
        bank=R[:min(g,max(0,2*(b-1-j)+g))] if getattr(c,'tuned',False) else []
        c.free_(bank)
        step(j,hist[j],R[:-1-j])
        c.reclaim(bank)
    return finish(c,R,out,step,True)

def nr(c,num,v,g,out,rule,neg,ext):
    assert rule in (0,1,4)
    bits=[ONE]+v+[ONE]
    if ext:
        s=c.alloc()[0];c.cx(num[-1],s);num=num+[s]
    R=c.alloc(g)+num
    assert len(num)<=out<=len(R)
    def step(j,a,tgt,back=False):
        l=len(R)-len(bits)-2-j
        win=tgt[max(l,0):]
        if not win:return
        cin=None if l>=0 else a if rule in (1,4) and l==-1 or rule==4 and l==-2 else bits[-l-1]
        A.frame(c,a,win)
        if rule==4 and l==-2:c.x(a)
        add(c,bits[max(-l,0):],win,cin,back)
        if rule==4 and l==-2:c.x(a)
        A.frame(c,a,win)
    for j in range(out-1):
        bank=R[:min(g,max(0,len(R)-len(bits)-2-j))] if getattr(c,'tuned',False) else []
        c.free_(bank);step(j,R[-1-j],R[:-1-j]);c.reclaim(bank)
    return finish(c,R,out,step,neg)

def sq_quotient(c,delta,v,s):
    # d = 2^(m+1)+2^m + sum_i (2 v_i-1) 2^i .
    # d^2 = (2^(m+2)-1)^2 - sum_(i>j) (v_i xor v_j) 2^(i+j+2).
    # At shift sh each pair at sh-1 is included as its own carry-in.
    assert s.mode==6 and s.r1==1 and s.m in (8,9)
    m=s.m;g=s.g1;out=26-m
    c.tag('DIV_SQUARED')
    e=c.alloc()[0];c.cx(delta[-1],e)
    R=c.alloc(g)+delta+[e]
    K=((1<<(m+2))-1)**2
    def step(j,a,tgt,back=False):
        sh=2*m+6-len(R)+j
        A.frame(c,a,tgt)
        t=(K+(1<<(sh-1)))>>sh if sh else K
        src=[ONE if (t>>b)&1 else None for b in range(len(tgt))]
        add(c,src,tgt,None,back)
        c.flip(tgt)
        for i in range(1,m+2):
            lo=max(0,sh-i-3)
            hi=min(i,m)
            if lo>=hi:continue
            base=i+lo+2-sh
            win=tgt[max(0,base):]
            if not win:continue
            terms=v[lo:hi]
            for w in terms:c.xor(w,v[i] if i<m else ONE)
            add(c,terms[1:] if base==-1 else terms,win,terms[0] if base==-1 else None,back)
            for w in terms:c.xor(w,v[i] if i<m else ONE)
        c.flip(tgt);A.frame(c,a,tgt)
    for j in range(out-1):step(j,R[-1-j],R[:-1-j])
    return finish(c,R,out,step,True)

def front(c,s):
    X=list(range(22));m=s.m
    c.tag('NORM')
    F=norm_root.st_norm(c,X)
    if s.bins:
        assert m==9 and s.dd==1
        c.tag('OPT_BEGIN')
        plus(c,[ONE],X[1:])
    c.tag('ROOT')
    old=A.add
    A.add=plus
    try:
        root.st_root(c,X,m)
        c.tag('CENTRE')
        root.st_centre(c,X,m)
    finally:A.add=old
    delta,v=X[:-m],X[-m:];D=[]
    if s.bins:
        c.tag('OPT_END')
        c.flip(delta[1:]);plus(c,[ONE],delta[1:]);c.flip(delta[1:])
    if s.mode==6:
        P=sq_quotient(c,delta,v,s)
    else:
        assert s.mode==4 and s.f==15
        if s.dd:
            c.tag('DIV1_DD')
            D=nr(c,delta,v,s.g1,26-m,s.r1,True,True)
        else:D=cont(c,delta,v,s)
        c.tag('DIV2')
        P=nr(c,D,v,s.g2,26-m,s.r2,False,not s.dd)
    return F,v,P

def quad(c,P,s):
    k=s.ho%10;B=s.B;w=len(P)
    assert k in (1,2)
    c.tag('QUADRATIC')
    lo=c.alloc(k);carry=c.alloc()[0]
    T=P[B:]
    acc=lo+P[:B]+[carry]
    lim=2*w-26
    fix=((1<<(2*w-28))*(s.dd+2)//2<<k)+s.bias
    for i in range(k):
        if fix>>i&1:c.x(lo[i])
    if fix>>(B+k)&1:c.x(carry)
    const=[ONE if fix>>(k+j)&1 else None for j in range(B)]
    if all(t==ONE for t in const):
        # (2^B-1) mod 2^(B+1) is a decrement and a top flip.
        c.x(carry);c.flip(acc[k:]);plus(c,[ONE],acc[k:]);c.flip(acc[k:])
    elif any(const):plus(c,const,acc[k:])
    if s.ho==32:
        # Adjust the linear coefficient using the two top signed digits.
        add(c,[T[-2]]+[T[-1]]*(len(acc)-2),acc[1:])
    # Fold all XOR rows into an accumulator under a single complement.
    c.flip(acc);c.flip(T[:-1])
    terms=[]
    for d in range(s.dd+1):
        for i in range(1,w-B+1):
            js=list(range(min(w-B,lim+k-d-i),i,-1))
            if not js:continue
            shift=lim+k-d-i-js[0]
            src=[T[-j] for j in js]
            for x in src:c.cx(T[-i],x)
            plus(c,src,acc[shift:])
            for x in src:c.cx(T[-i],x)
            terms.extend((i,j,lim+k-d-i-j) for j in js)
    c.flip(T[:-1]);c.flip(acc)
    # Sub-ULP residue bit 0 is affine in T, bit 1 is at most quadratic.
    # The latter can be measured with Clifford-only sign repayment at this cut.
    sample=np.arange(1<<len(T),dtype=np.int64)
    bits=[sample>>i&1 for i in range(len(T))]
    value=sample*0+fix
    if s.ho==32:value+=2*(bits[-2]-2*bits[-1])
    for i,j,sh in terms:value-=((bits[-i]^(i>1))^(bits[-j]^(j>1)))<<sh
    assert value.min()>=0 and value.max()<(1<<k)*((1<<B)+1),(value.min(),value.max())
    for i,x in enumerate(lo):
        anf=prefix.anf(bits,(value>>i)&1,2);assert anf is not None
        if all(len(term)<=1 for term in anf):
            logic.plain(c,x,T,anf);c.free_([x])
        else:
            ix=len(c.ops);debt=c.hmr(x)
            logic.plain(c,None,T,anf,phase=debt)
            def rebuild(x=x,anf=anf):logic.plain(c,x,T,anf)
            c.install(ix,rebuild)
            c.free_([x])
    c.tag('LIFT')
    # One carry is both the high-word increment and the fractional output.
    plus(c,[],T,carry)
    return [carry]+P



