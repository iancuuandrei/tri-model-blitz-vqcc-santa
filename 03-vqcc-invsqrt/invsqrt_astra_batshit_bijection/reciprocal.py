# SPDX-License-Identifier: Apache-2.0
"""A complete signed odd reciprocal multiplier, XOR square, and optional direct head.
All generated counts include inverse and phase routing. No denominator register
or signed-product bit is treated as a compile-time constant except fixed bits.
"""
import json
from pathlib import Path
import numpy as np
from core import K,A,ONE,ROOT,root,norm_root,Tape
from numeric import reference
N = 3_133_452

def table(m,frac,p=27,minimax=False):
    d = 2*np.arange(1<<m,2<<m,dtype=np.int64)+1
    R = d << (9-m)
    # Nearest positive odd integer to 2^(26+frac)/R^2. Ties upward.
    if minimax:
        # Replace 5 z^3/2 by 15 z/(8 d^2) at |z| <= 1/d.
        M = 2 * (((1<<(p-1+frac))*(8*d*d+15))//(16*R*R*d*d))+1
    else:
        M = 2 * ((1<<(p-1+frac))//(2*R*R))+1
    H = ((1<<(27+m))+(d>>1))//d
    return M,H

def mathematical(x, m, l, frac, split,p=27,minimax=False,bias=None):
    k = (21-np.floor(np.log2(x)).astype(int))//2
    n = x << (2*k)
    q = np.sqrt(n).astype(np.int64) >> (10-m)
    d = 2*q+1
    R = d << (9-m)
    assert np.all(((R-(1<<(9-m)))**2<=n)&(n<(R+(1<<(9-m)))**2))
    delta = n-R*R
    M,H = table(m,frac,p,minimax)
    if bias is not None:
        H += bias
    v = q-(1<<m)
    P = (-delta*M[v]+((1<<(frac-1)) if minimax else 0))>>frac
    assert np.max(np.abs(P)) < 1<<(p-1-m)
    step = p-1-m-l
    Z = 2*(P>>(step+1))+1
    h=p+1-2*step
    C = (3*Z*Z + ((1<<(h-1)) if minimax else 0))>>h
    U = P+C
    shift=27+m-p
    if split:
        tail = (U<<shift)//d
        assert np.all((-1<<(25-m)) <= tail) and np.all(tail<(1<<(25-m)))
        y = H[v]+tail
    else:
        y = ((U+(1<<p))<<shift)//d
        assert np.all((y>=0)&(y<(1<<26)))
    return (y.astype(np.uint64) << (k.astype(np.uint64)+np.uint64(28))), k, np.max(np.abs(Z))

def rom(c,control,target,values):
    # Binary unary iteration with one charged product per sibling pair.
    def walk(k, mask, sel):
        if k<0:
            val = int(values[mask])
            for i,t in enumerate(target):
                if val>>i&1:
                    c.cx(sel,t)
            return
        w=control[k]
        t=c.and_compute(sel,w)
        walk(k-1,mask|(1<<k),t)
        c.cx(sel,t)
        walk(k-1,mask,t)
        c.cx(sel,t)
        c.and_erase(sel,w,t)
    w=control[-1]
    walk(len(control)-2,1<<(len(control)-1),w)
    c.x(w)
    walk(len(control)-2,0,w)
    c.x(w)

def emit(m,l,frac,split,p=27,minimax=False,bias=None):
    c=Tape(240)
    c.narrow=False
    c.tag("normalization")
    X=list(range(22))
    F=norm_root.st_norm(c,X)
    c.tag("root")
    root.st_root(c,X,m)
    root.st_centre(c,X,m)
    delta,v=X[:22-m],X[22-m:]
    d=[ONE]+v+[ONE]
    M,H=table(m,frac,p,minimax)
    if bias is not None:
        H += bias
    shift=27+m-p
    def extend(x,n):
        return (x+x[-1:]*n)[:n]
    def rotate(word):
        # Multiply a zero-extended word by 2^k modulo 2^36.
        ext=c.alloc(36-len(word))
        W=word+ext
        start=len(c.ops)
        for i,kbit in enumerate(F):
            step=1<<i
            for j in range(len(W)-step-1,-1,-1):
                c.cswap(kbit,W[j],W[j+step])
        stop=len(c.ops)
        for j,w in enumerate(W):
            c.zp(w,1<<(28+j))
        c.ops.extend(c.mirror(c.ops[start:stop]))
        c.free_(ext)
    def phase(word,signed=False):
        if not signed:
            rotate(word)
            return
        # Magnitude bits (including the sign position) as an unsigned word,
        # followed by the correction -sign*2^L, shifted on the same k.
        rotate(word)
        sign=word[-1]
        z=c.alloc(10)
        lanes=[sign]+z
        start=len(c.ops)
        for i,kbit in enumerate(F):
            step=1<<i
            for j in range(len(lanes)-step-1,-1,-1):
                c.cswap(kbit,lanes[j],lanes[j+step])
        stop=len(c.ops)
        for j,w in enumerate(lanes):
            c.zp(w,-(1<<(28+len(word)+j)))
        c.ops.extend(c.mirror(c.ops[start:stop]))
        c.free_(z)
    headcost=0
    if split:
        c.tag("direct_head")
        y=c.alloc(26)
        a=len(c.ops)
        rom(c,v,y,H)
        inv=c.mirror(c.ops[a:])
        phase(y)
        c.ops.extend(inv)
        c.free_(y)
        headcost=c.toffolis_exp(c.ops[a:])
    section=len(c.ops)
    c.tag("M")
    L=int(max(M)).bit_length()
    code=c.alloc(L)
    rom(c,v,code,(M+(1<<L)-1)//2)
    c.tag("signed_multiply")
    product=c.alloc(p-m+frac)
    if minimax:
        c.x(product[frac-1])
    for i,ctrl in enumerate(code):
        w=product[i:]
        c.x(ctrl)
        A.fadd(c,ctrl,extend(delta,len(w)),w)
        c.x(ctrl)
    P=product[frac:]
    c.tag("signed_square")
    # Magnitude midpoint square via signed digit pairs.
    z=P[::-1][:l]
    c.flip(z[1:])
    sq=c.alloc(2*l)
    origin=((1<<l)-1)**2
    c.flip([w for i,w in enumerate(sq) if origin>>i&1])
    for i in range(1,l):
        bits=z[i:][::-1]
        for w in bits:
            c.cx(z[i-1],w)
        out=sq[l-i+2:]
        c.flip(out)
        A.add(c,bits,out)
        c.flip(out)
        for w in bits:
            c.cx(z[i-1],w)
    c.flip(z[1:])
    triple=c.alloc(2*l+2)
    for a,b in zip(sq,triple[1:]):
        c.cx(a,b)
    A.add(c,sq,triple)
    h=p+1-2*(p-1-m-l)
    if minimax:
        A.add(c,[ONE],triple[h-1:])
    C=triple[h:]
    c.tag("numerator")
    qbits=26-m if split else 26
    acc=c.alloc(qbits+m+2)
    for a,b in zip(extend(P,len(acc)-shift),acc[shift:]):
        c.cx(a,b)
    A.add(c,C,acc[shift:])
    if split:
        A.add(c,d,acc[qbits-1:])
    else:
        A.add(c,[ONE],acc[27+m:])
    c.tag("division")
    # First subtraction is unconditional. Each new high bit is an old sign.
    for i in range(qbits-1,-1,-1):
        win=acc[i:i+m+3]
        if i==qbits-1:
            c.flip(win)
            A.add(c,d,win)
            c.flip(win)
        else:
            A.fadd(c,acc[i+m+3],d,win)
    y=acc[m+2:]
    c.flip(y[:-1] if split else y)
    stop=len(c.ops)
    rev=c.mirror(c.ops[section:stop])
    c.tag("phase")
    phase(y,split)
    phasecost=c.toffolis_exp(c.ops[stop:])
    # The independent head phase, if used, is already self-contained.
    norm_end=next(i for i,t,n in c.tags if t in ("direct_head","M"))
    front=c.ops[:norm_end]
    operand=c.ops[section:stop]
    forward=c.toffolis_exp(front)+c.toffolis_exp(operand)
    undo=c.toffolis_exp(rev)+c.toffolis_exp(c.rev(front))
    c.ops.extend(rev)
    c.ops.extend(c.rev(front))
    assert c.toffolis_exp()==forward+undo+headcost+phasecost
    rotations=[g[2] for g in c.ops if g[0]=="ZP"]
    nr=sum(bool(a%(1<<61)) for a in rotations)
    nt=sum(a%(1<<62)==1<<61 for a in rotations)
    return c,dict(Q=c.peak,forward=forward,undo=undo,head_including_undo=headcost,
                  read_and_unroute=phasecost,total=c.toffolis_exp(),nrot=nr,nT=nt,
                  M_bits=L,divider_rows=qbits)

def study():
    from math import log2,pi
    opts=[(m,l,f,k) for m,l in [(7,12),(8,10),(9,8)] for f in [13,15] for k in (False,True)]
    result=[]
    for args in opts:
        c,stats=emit(*args)
        result.append(dict(args=args,**stats,margin=1<<62,failures=0,max_ratio=0))
        x = np.r_[np.arange(1,258),np.random.default_rng(413).integers(1,N+1,600)]
        s=K.Sim(len(x),c.peak)
        s.set_word(range(22),x)
        s.run(c.ops)
        target,_,_=mathematical(x,*args)
        assert np.array_equal(s.get_word(range(22)),x) and not s.q[22:].any()
        assert not s.sign.any()
        ix=np.flatnonzero(s.ang!=target)
        if len(ix):
            raise AssertionError((args,len(ix),[(int(x[i]),int(target[i]),int(s.ang[i])) for i in ix[:5]]))
        print(args,stats,flush=True)
    for a in range(1,N+1,65536):
        x=np.arange(a,min(a+65536,N+1),dtype=np.int64)
        truth,tol=reference(x)
        for r in result:
            val,_,_=mathematical(x,*r['args'])
            err=np.abs((val-truth).view(np.int64))
            margin=tol-err
            j=int(margin.argmin())
            if int(margin[j])<r["margin"]:
                r.update(margin=int(margin[j]),worst_margin_x=int(x[j]))
            ratio=err/tol
            j=int(ratio.argmax())
            if float(ratio[j])>r["max_ratio"]:
                r.update(max_ratio=float(ratio[j]),worst_ratio_x=int(x[j]))
            r["failures"]+=int((margin<0).sum())
    for r in result:
        if r["margin"]>0:
            eps=pi*r["margin"]/((1<<64)*r["nrot"])
            r["expected_score"]=r["Q"]*(r["total"]+(r["nT"]+r["nrot"]*(.56*log2(1/eps)+5.3))/4)
        print(r,flush=True)
    (ROOT/"analysis/reciprocal.json").write_text(json.dumps(dict(inputs=N,models=result),indent=2)+"\n")

if __name__=="__main__":
    study()
