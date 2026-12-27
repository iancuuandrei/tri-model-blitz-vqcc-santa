# SPDX-License-Identifier: Apache-2.0
"""Root and both divider families. No precompiled quotient or correction circuit."""
from core import *
import model

def divider(c,data,v,top,cut,nrows,mid=False):
    m=len(v)
    src=[ONE]+v+[ONE]
    r=dict(enumerate(data))
    start=len(data)-1
    assert start==top+m+3
    floor=start-nrows
    assert -cut<=floor<=0
    history=[]
    for t in range(top,top-nrows,-1):
        a=t+m+3
        s=r[a]
        if -cut<=t<0:
            r[t]=c.alloc()[0]
            if mid and t==-1:c.x(r[t])
        p=max(-cut,t)
        j=p-t
        W=[r[i] for i in range(p,a)]
        A=src[j:]
        z=src[j-1] if j else None
        history.append((s,A,W[:max(0,floor-p)],z))
        if -cut<=t<=-2 and (not mid or t<=-3):
            # Two fresh low positions have opposite bits before this row.
            c.x(W[0])
            c.xor(W[1],v[0],s,ONE)
            row(c,s,src[2:],W[2:],v[0])
        else:
            row(c,s,A,W,z)
    clear(c,[r[i] for i in range(-cut,floor)],history,r.get(-1) if mid else None)
    return [r[i] for i in range(floor,start+1)]

def clear(c,rem,history,one=None):
    if not rem:return
    c.tag(c.tags[-1][1]+'_REC')
    # Recreate only the residue below the last retained sign, from known
    # zero extensions and the signs. This rule never assumes A0 is zero.
    start=len(c.ops)
    marks=[c.hmr(w) for w in rem]
    def undo():
        if one is not None:c.x(one)
        for s,A,W,z in history:
            if not W:continue
            for w in W:c.xor(w,ONE,s)
            flip=[a[0] for a in list(A)+[z] if isinstance(a,tuple)]
            c.flip(flip)
            src=[a[0] if isinstance(a,tuple) else a for a in A]
            cin=z[0] if isinstance(z,tuple) else z
            if len(W)==1:c.xor(W[0],src[0],cin)
            else:NW.game_add(c,src,W,cin,{},len(c.free))
            c.flip(flip)
            for w in W:c.xor(w,ONE,s)
        for w,b in zip(rem,marks):c.z(w,b)
    c.install(start,undo)
    c.free_(rem)

def continued(c,data,v,f,bp):
    m=len(v)
    sc=2 if m==10 else 0
    reg={i+f-sc:w for i,w in enumerate(data)}
    floor=f+23-m-bp
    assert floor<=f
    old=f-sc
    history=[]
    signs=[]
    for j in range(1,bp-1):
        hi=f+22-m-j
        s=reg[hi]
        e=f+2*(9-m-j)
        bits=[(a,) for a in signs[::-1]]+v+[ONE]
        p=max(0,e)
        if p<old:
            for i in range(old-1,p-1,-1):reg[i]=c.alloc()[0]
        if e>=0 and old-p>=2:
            # At the two fresh bits the signed update is always +3.
            # Bit two is unchanged. The high addend takes carry !s.
            c.x(reg[p]);c.x(reg[p+1])
            base=p+3
            sub=bits;cin=(s,)
            W=[reg[i] for i in range(base,hi)]
            pre=[reg[p],reg[p+1]]
            for a in pre:
                if a in [reg[i] for i in range(floor) if i in reg]:
                    history.append((ONE,[ONE],[a],None))
        elif e>=0:
            base=p
            W=[reg[i] for i in range(p,hi)]
            assert p>=floor
            cp=c.alloc()[0];c.cx(s,cp)
            sub=[ONE,cp,(s,)]+bits
            cin=None
        elif e==-2:
            # At a two-bit cut the lowest source bit and round bit sum to 1.
            W=[reg[i] for i in range(hi)]
            sub=[ONE]+bits;cin=None;base=0
        else:
            idx=-e-3
            W=[reg[i] for i in range(hi)]
            sub=bits[idx:];cin=bits[idx-1];base=0
        history.append((s,sub,W[:max(0,floor-base)],cin))
        assert len(sub)==len(W)-1,(len(sub),len(W),j,e)
        for w in W:c.xor(w,ONE,s)
        negative=[a[0] for a in sub+[cin] if isinstance(a,tuple)]
        c.flip(negative)
        plus(c,[a[0] if isinstance(a,tuple) else a for a in sub],W,cin[0] if isinstance(cin,tuple) else cin)
        c.flip(negative)
        for w in W:c.xor(w,ONE,s)
        if e>=0 and old-p<2:c.cx(s,cp);c.free_([cp])
        old=min(p,old)
        signs.append(s)
    clear(c,[reg[i] for i in range(floor)],history)
    return [reg[i] for i in range(floor,f+22-m)]

def emit(c,s):
    m,cr,f1,f2,f,mo1,mo2=s
    assert mo1==mo2==0 and f1%2==0 if cr else mo1==mo2==0
    X=list(range(22))
    c.tag('NORM');F=norm_root.st_norm(c,X)
    c.tag('ROOT');root.st_root(c,X,m)
    c.tag('CENTRE')
    delta,v=X[:22-m],X[22-m:]
    sc=2 if m==10 else 0
    if not sc:root.st_centre(c,X,m)
    else:
        # The last root trial subtracted q^2 for odd q and (q+1)^2 for even q.
        # Produce n-q(q+1)-1 by subtracting q+1 or adding q. Two low ones give 4n-d^2.
        A.frame(c,v[0],delta)
        c.flip(v)
        cp=c.alloc()[0];c.cx(v[0],cp)
        plus(c,v+[ONE],delta,cp)
        c.cx(v[0],cp);c.free_([cp])
        c.x(v[0]);A.frame(c,v[0],delta);c.x(v[0])
        lo=c.alloc(2);c.flip(lo)
        delta=lo+delta
    bp=22-m+f
    c.tag('DIV1')
    if cr:
        a=continued(c,delta,v,f1,bp)
    else:
        ext=c.alloc()[0];c.cx(delta[-1],ext)
        a=divider(c,delta+[ext],v,19-2*m+sc,f1-sc,bp-1)
    c.x(a[-1])
    c.tag('DIV2')
    if cr:
        sx=c.alloc()[0];c.cx(a[-1],sx)
        a=a+[sx]
    assert len(a)==bp
    P=divider(c,a,v,bp-m-4,f2,bp-1,True)
    c.flip(P[:-1])
    return F,v,P

def words(x,s):
    m,cr,f1,f2,f,mo1,mo2=s
    k,n,d,r=model.norm(x,m)
    b=22-m+f
    if cr:A,rem=model.root_cont(d,m,r,f1,b-2)
    else:
        sc=2 if m==10 else 0
        A,rem=model.div(d,m,r,19-2*m+sc,f1-sc,b-1)
    P,rem=model.div(d,m,~A,b-m-4,f2,b-1,1<<(f2-1))
    return k,d>>1,P

