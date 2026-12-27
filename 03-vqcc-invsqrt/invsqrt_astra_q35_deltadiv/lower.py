# SPDX-License-Identifier: Apache-2.0
"""Bounded-space compilation of sums of signed Boolean parities."""
from primitives import *
from collections import defaultdict

def neg(c,t):
    for w in t:c.x(w)

def dense(c,src,tgt,borrow):
    """Add an unpadded dense source, restoring the carry-in. The top may be a literal."""
    n=len(tgt)
    if n==0:return
    if n==1:
        NW._xor_src(c,src[0],tgt[0])
        NW._xor_src(c,borrow,tgt[0])
        return
    if c.live+2<=c.cap and NW.plan(n-2,c.cap-c.live)[0] is not None:
        add(c,src,tgt,borrow)
    else:
        inplace(c,src,tgt,borrow)

def increment(c,t,ctl=None):
    """t += ctl or 1. Use dirty-register addition and its complement for long increments."""
    if not t:return
    n=len(t)
    free=c.cap-c.live
    if n==1:
        if ctl is None:c.x(t[0])
        else:c.cx(ctl,t[0])
        return
    if free>=2 and NW.plan(max(n-2-int(ctl is None),0),free)[0] is not None:
        add(c,[],t,ONE if ctl is None else ctl)
        return
    dirty=sorted(set(range(c.next))-set(t)-set(c.free)-{ctl})
    if n>=4 and len(dirty)>=n-1 and (free or ctl is not None):
        d=dirty[:n-1]
        q=c.alloc(1)[0] if free else ctl
        # F when ctl=1 is -(D+q) - (~D+q) = 1 - 2q, else zero.
        if not free:neg(c,t)
        def flip(ws):
            for w in ws:
                if ctl is None:c.x(w)
                else:c.cx(ctl,w)
        flip(t)
        dense(c,d+[None],t,q)
        flip(t)
        flip(d)
        neg(c,t)
        if ctl is None:c.x(t[-1])
        else:c.cx(ctl,t[-1])
        dense(c,d+[None],t,q)
        neg(c,t)
        flip(d)
        if free:c.free_([q])
        else:neg(c,t)
        return
    if n>=5 and free and len(dirty)<n-1:
        k=n//2
        w=c.alloc(1)[0]
        controls=([ctl] if ctl is not None else [])+t[:k]
        mcx(c,controls,w,t[k:]+dirty)
        increment(c,t[k:],w)
        mcx(c,controls,w,t[k:]+dirty)
        c.free_([w])
        increment(c,t[:k],ctl)
        return
    for i in reversed(range(n)):
        mcx(c,([] if ctl is None else [ctl])+t[:i],t[i],dirty+t[i+1:])

def runadd(c,data,t):
    """Add a contiguous string at the bottom, exact modulo 2^len(t)."""
    if not data or not t:return
    data=data[:len(t)]
    n=len(t)
    if len(data)==1:return increment(c,t,data[0])
    free=c.cap-c.live
    if free>=2 and NW.plan(n-2,free)[0] is not None:
        return add(c,data,t)
    if free and len(data)>=n-1:
        q=c.alloc(1)[0]
        dense(c,(data+[None])[:n],t,q)
        c.free_([q])
        return
    dirty=sorted(set(range(c.next))-set(c.free)-set(t)-set(data))
    k=len(data)
    if free and len(dirty)>=n-k-1:
        q=c.alloc(1)[0]
        d=dirty[:n-k-1]+[None]
        dense(c,data+d,t,q)
        neg(c,t[k:])
        dense(c,d,t[k:],q)
        neg(c,t[k:])
        c.free_([q])
        return
    for i,a in enumerate(data):increment(c,t[i:],a)

def xor_matrix(masks):
    """Row reduction on a list of coefficient masks. Return reversible XOR schedule."""
    used=0
    cols=list(masks)
    plan=[]
    pivots=[]
    for j in range(len(cols)):
        choices=cols[j]&~used
        if not choices:return None
        pivot=choices&-choices
        used|=pivot
        pv=pivot.bit_length()-1
        pivots.append(pv)
        rest=cols[j]^pivot
        for k in range(rest.bit_length()):
            if (rest>>k)&1:plan.append((k,pv))
        for l in range(j+1,len(cols)):
            if cols[l]&pivot:cols[l]^=rest
    return pivots,plan

def decompose(terms,nb):
    """Signed add/subtract words of independent affine parities. Runs are contiguous."""
    groups={1:defaultdict(list),-1:defaultdict(list)}
    for mask,wt in sorted(terms.items()):
        if not mask or not wt:continue
        for k in range(min(nb,abs(wt).bit_length())):
            if abs(wt)>>k&1:groups[1 if wt>0 else -1][k].append(mask)
    for sign,group in groups.items():
        while group:
            k=min(group)
            masks=[]
            while k+len(masks) in group:
                pos=k+len(masks)
                options=[q for q in group[pos] if xor_matrix(masks+[q]) is not None]
                if not options:break
                mask=min(options,key=lambda q:(q.bit_count(),q))
                masks.append(mask)
                group[pos].remove(mask)
                if not group[pos]:del group[pos]
            yield sign,k,masks

def parity_sum(c,sig,t,terms):
    for sign,i,ms in decompose(terms,len(t)):
        piv,ops=xor_matrix(ms)
        for a,b in ops:c.cx(sig[a],sig[b])
        if sign<0:neg(c,t[i:])
        runadd(c,[sig[u] for u in piv],t[i:])
        if sign<0:neg(c,t[i:])
        for a,b in reversed(ops):c.cx(sig[a],sig[b])
    const(c,t,terms.get(0,0))

def const(c,t,x):
    x%=1<<len(t)
    if x==0:return
    lo=(x&-x).bit_length()-1
    t=t[lo:]
    x>>=lo
    free=c.cap-c.live
    if free>=2 and NW.plan(max(0,len(t)-3),free)[0] is not None:
        return add(c,[ONE if x>>i&1 else None for i in range(len(t))],t)
    for i in range(len(t)):
        if x&1:
            sub=(x&3)==3
            if sub:neg(c,t[i:])
            increment(c,t[i:])
            if sub:neg(c,t[i:])
            x+=1 if sub else -1
        x>>=1

def anf(values):
    f=np.array(values,dtype=np.int64)
    assert len(f)&(len(f)-1)==0
    for i in range(len(f).bit_length()-1):
        a=f.reshape(-1,2,1<<i)
        a[:,1,:]^=a[:,0,:]
    return {int(i):int(f[i]) for i in np.flatnonzero(f)}

def lookup(c,control,out,values):
    """Exact multi-output ANF with shared prefix conjunctions."""
    assert len(values)==1<<len(control)
    work=anf(values)
    def walk(parts,acc,avail):
        for mask,val in parts.items():
            if mask.bit_count()<=1:
                controls=acc+[control[b] for b in range(len(control)) if mask>>b&1]
                for i,w in enumerate(out):
                    if val>>i&1:mcx(c,controls,w,sorted(set(range(c.next))-set(controls)-{w}-set(c.free)))
        parts={k:v for k,v in parts.items() if k.bit_count()>1}
        if not parts:return
        top=max(range(len(control)),key=lambda i:sum((k>>i)&1 for k in parts))
        select={k^(1<<top):v for k,v in parts.items() if k>>top&1}
        if acc and avail:
            u=c.and_compute(acc[0],control[top])
            walk(select,[u],avail-1)
            c.and_erase(acc[0],control[top],u)
        else:walk(select,acc+[control[top]],avail)
        walk({k:v for k,v in parts.items() if not (k>>top&1)},acc,avail)
    walk(work,[],c.cap-c.live)
