"""Small-space reversible building blocks. The data-dependent tables here are coefficient functions only."""
from pathlib import Path
import math, json, sys, itertools
import numpy as np
HERE=Path(__file__).resolve().parent
ARCH=HERE.parent
Z=ARCH/'chair'/'fusion36'
NXT=ARCH/'next'
sys.path[:0]=[str(Z),str(NXT),str(ARCH/'measure35')]
from core import Tape, K, NW, ONE, plus
from functools import lru_cache

def blank(width,used):
    c=Tape(width)
    c.free=[i for i in reversed(range(width)) if i not in used]
    c.live=c.peak=len(used)
    c.variant='root'
    return c

def dirty(c,avoid,n):
    ws=[w for w in range(c.cap) if w not in avoid and w not in c.free]
    assert len(ws)>=n
    return ws[:n]

def repeat_compute(c,at):
    # Only for a self-contained unitary/temporary-AND segment.
    c.ops.extend(c.mirror(c.ops[at:]))

def product(c,cs,t,work):
    n=len(cs)
    if n==0:c.x(t);return
    if n==1:c.cx(cs[0],t);return
    if n==2:c.ccx(*cs,t);return
    if c.free:
        a=c.and_compute(*cs[:2])
        product(c,[a]+cs[2:],t,work)
        c.and_erase(*cs[:2],a)
        return
    # Borrowed conjunction chain. The first and last pass cancel all dirty inputs.
    assert len(work)>=n-2
    for _ in range(2):
        c.ccx(cs[-1],work[n-3],t)
        for i in range(n-2,1,-1):c.ccx(cs[i],work[i-2],work[i-1])
        c.ccx(cs[0],cs[1],work[0])
        for i in range(2,n-1):c.ccx(cs[i],work[i-2],work[i-1])

def fan(c,targets,controls,dirtybank):
    if not targets:return
    q=targets[0]
    for w in targets[1:]:c.cx(q,w)
    product(c,controls,q,dirtybank)
    for w in targets[1:]:c.cx(q,w)

def anf(values):
    z=list(map(int,values));j=1
    while j<len(z):
        for i in range(len(z)):
            if i&j:z[i]^=z[i^j]
        j*=2
    return z

def lookup(c,x,y,values):
    """XOR vector of functions of x into y. Share subproducts and equal output masks."""
    assert len(values)==1<<len(x) and len(set(x+y))==len(x)+len(y)
    mask=(1<<len(y))-1
    bank=dirty(c,x+y,max(0,len(x)-2))
    def emit(rows):
        high=[]
        for cs,v in rows:
            if len(cs)<=2:
                fan(c,[q for i,q in enumerate(y) if v>>i&1],list(cs),bank)
            else:high.append((cs,v))
        if not high:return
        # A pair of controls is reusable as long as it occurs in the same branch.
        from collections import Counter
        pairs=Counter(p for cs,v in high for p in itertools.combinations(cs,2))
        (a,b),hits=pairs.most_common(1)[0]
        if hits==1:
            for cs,v in high:fan(c,[q for i,q in enumerate(y) if v>>i&1],list(cs),bank)
            return
        yes=[];no=[]
        for cs,v in high:
            if a in cs and b in cs:yes.append((cs-{a,b},v))
            else:no.append((cs,v))
        if c.free:
            w=c.and_compute(a,b)
            emit([(cs|{w},v) for cs,v in yes])
            c.and_erase(a,b,w)
        else:
            # One borrowed bit for an entire set of columns. Recursing with the
            # same bit would invalidate its fanout, so emit the nested terms
            # with a disjoint borrowed bank instead.
            w=bank[0]
            for _ in range(2):
                c.ccx(a,b,w)
                for cs,v in yes:fan(c,[q for i,q in enumerate(y) if v>>i&1],list(cs)+[w],bank[1:])
        if no:emit(no)
    emit([(frozenset(q for j,q in enumerate(x) if (k>>j)&1),v&mask) for k,v in enumerate(anf(values)) if v&mask])

def add_mod(c,src,tgt,cin=None):
    """Modular add with a narrow carry bank. Unused high source digits are zero."""
    assert len(src)<=len(tgt)
    if getattr(c,'repairing',False):
        assert cin is None
        add0(c,src,tgt)
        return
    if len(tgt)<=2 or len(c.free)>=2 and NW.plan(len(tgt)-2,len(c.free))[0] is not None:
        plus(c,src,tgt,cin)
        return
    if len(tgt)<=1:return
    # A complete dirty high source can be subtracted back above the split.
    d=len(src)
    if not c.free and cin is None:
        add0(c,src,tgt)
        return
    pad=dirty(c,src+tgt+[cin],len(tgt)-d)
    NW.cuccaro_add(c,src+pad,tgt,cin,{})
    if pad:
        c.flip(tgt[d:])
        if not c.free:add0(c,pad,tgt[d:])
        else:NW.cuccaro_add(c,pad,tgt[d:],None,{})
        c.flip(tgt[d:])

def add0(c,src,tgt):
    """Carry stored in a source bit. Zero-ancilla ripple, modulo 2**len(tgt)."""
    n=len(tgt)
    if n==0 or not src:return
    if n==1:c.cx(src[0],tgt[0]);return
    if len(src)<n:
        pad=dirty(c,src+tgt,n-len(src))
        add0(c,src+pad,tgt)
        c.flip(tgt[len(src):]);add0(c,pad,tgt[len(src):]);c.flip(tgt[len(src):])
        return
    # Let p_i = b_i XOR a_i. Carry recurrence is
    # c_{i+1} = a_i XOR (p_i AND (a_i XOR c_i)).
    for i in range(n):c.cx(src[i],tgt[i])
    for i in range(n-1,0,-1):c.cx(src[i-1],src[i])
    for i in range(n-1):c.ccx(src[i],tgt[i],src[i+1])
    # src[i] now equals a_i XOR c_i. Uncompute the chain while
    # transforming the sum on each target, then remove the restored a_i.
    for i in range(n-1,0,-1):
        c.cx(src[i],tgt[i]);c.ccx(src[i-1],tgt[i-1],src[i])
    for i in range(1,n):c.cx(src[i-1],src[i]);c.cx(src[i],tgt[i])

def add_table(c,x,y,vals,chunk=None):
    """Stream disjoint chunks of a virtual operand into y, most significant first."""
    assert len(c.free)>=1
    high=len(y)
    while high:
        n=min(chunk or len(c.free),len(c.free),high)
        lo=high-n
        v=[(int(w)>>lo)&((1<<n)-1) for w in vals]
        if lo==high-1==len(y)-1:
            lookup(c,x,y[-1:],v)
        elif any(v):
            s=c.alloc(n);at=len(c.ops)
            lookup(c,x,s,v)
            undo=c.mirror(c.ops[at:])
            add_mod(c,s,y[lo:])
            c.ops.extend(undo);c.free_(s)
        high=lo

