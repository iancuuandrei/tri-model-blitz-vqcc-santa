# SPDX-License-Identifier: Apache-2.0
"""Paired continued fractions for the public 70-word DQI benchmark only.

The carrier consists of actual words from the upper half of the same input.
Array copies below batch logical word operations, not extra persistent ports.
"""
from pathlib import Path
import sys
lab=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(lab/'free_width_arch_09'/'chair'))
import dual35 as j
import double35 as oracle
import idle35 as idle
import numpy as np
from collections import Counter
import json
import hashlib

ROUND=lab/'free_width_arch_09'
I=j.I
mul=j.mul
sq=j.sq


# Counts of a reversible word schedule. Calls group equal branches on the CPU.
# The vector temporaries below materialize some linear combinations in parallel.
# A scale replaces a live word by a nonzero multiple. Only inverse directions
# that explicitly use 1/c incur an inversion in this algebraic model.
TAGS=('encode','head','update','synthesis','carrier','join','boundary',
      'project','shear_basis','shear','out','large_jump','leaf','probe','direct')
OPS=('accumulate','scale','inversion','frob','xor')
class Costs:
    def __init__(self,N):
        self.by=np.zeros((len(TAGS),len(OPS)),np.int64)
        self.rows=np.zeros((N,len(OPS)),np.int32)
        self.events=Counter()
        self.probing=False
    def add(self,id,tag,m=0,s=0,v=0,q=0,x=0):
        if self.probing:tag='probe'
        p=np.array((m,s,v,q,x+m),np.int32)
        self.by[TAGS.index(tag)]+=len(id)*p.astype(np.int64)
        self.rows[id]+=p
    def event(self,key,id):
        self.events[key]+=len(id)

def eq(x,y):
    assert x.shape==y.shape and np.array_equal(x,y), (x.shape,y.shape)
def first(x):
    return j.first(x)
def groups(x):
    for a in np.unique(x):
        yield int(a),np.flatnonzero(x==a)
def accum(z):
    return np.bitwise_xor.reduce(z,axis=0)

def tri(x,a,inv,c,id,tag,unit=False,start=0,power=False):
    """x[start:] <- [a*x][start:] on this band, or its inverse.
    x[:start] remains in the lower basis. Solve up, multiply down.
    power=True means the coefficientwise square, evaluated as needed.
    """
    n=len(x)
    if n==start:return
    assert a[0].all()
    if unit:assert np.all(a[0]==1)
    g=sq(a[0]) if power else a[0]
    diag=I[g] if inv and not unit else g
    nz=0
    for i in (range(start,n) if inv else range(n-1,start-1,-1)):
        k=min(i,len(a)-1)
        if not inv and not unit:x[i]=mul(diag,x[i])
        if k:
            w=a[1:k+1]
            x[i]^=accum(mul(sq(w) if power else w,x[i-k:i][::-1]))
            nz+=k
        if inv and not unit:x[i]=mul(diag,x[i])
    c.add(id,tag,nz,0 if unit else n-start,int(inv and not unit),
          (nz+n-start) if power else 0)

def product_band(x,a,b,offset,c,id,tag):
    """x ^= [a*b]_{offset:offset+len(x)}, operands disjoint from x."""
    count=0
    for j0,s in enumerate(a):
        l=max(0,j0-offset)
        h=min(len(x),len(b)+j0-offset)
        if h>l:
            x[l:h]^=mul(s,b[l+offset-j0:h+offset-j0])
            count+=h-l
    if count:c.add(id,tag,count)

def parse(t):
    """Parse from surviving prefix only, never from a saved decision."""
    offset=np.zeros(t.shape[1],np.int32)
    todo=[]
    for o in range(0,len(t),2):
        sel=np.flatnonzero(offset==o)
        if not len(sel):continue
        for e,g in groups(first(t[o:,sel])):
            k=2*e+2
            assert k<=len(t)-o
            ii=sel[g]
            todo.append((o,e,ii))
            offset[ii]+=k
    assert (offset==len(t)).all()
    return todo

def local(u,v,e,c,id,undo):
    """Two live banks [U|V] -> [0^e d U' | V' Cj Cv] in the same words."""
    L=len(u)
    k=e+2
    h=e+k
    b=L-e
    assert h<=L
    if h<L:c.event('band_%d_%d'%(L,e),id)
    if not undo:
        J=u[e:]
        assert J[0].all() and v[0].all() and not u[:e].any()
        tri(v[:k],J,True,c,id,'head')
        product_band(v[k:b],v[:k],J,k,c,id,'update')
        # This is a permutation of the two banks.
        return np.vstack((u[:e],v[:b])),np.vstack((J,v[b:]))
    J=v[:b]
    assert J[0].all() and u[e].all() and not u[:e].any()
    product_band(u[h:],u[e:h],J,k,c,id,'update')
    tri(u[e:h],J,False,c,id,'head')
    return np.vstack((u[:e],J)),np.vstack((u[e:],v[b:]))

def encode(s,n,c,id):
    # First n-1 upper words become the positive coefficients of L, L0=1.
    N=s.shape[1]
    u=s[:n].copy()
    v=np.vstack((np.ones((1,N),np.int32),s[n:2*n-1]))
    tri(u,v,False,c,id,'encode',True)
    cursor=np.zeros(N,np.int32)
    for o in range(0,n,2):
        sel=np.flatnonzero(cursor==o)
        if not len(sel):continue
        for e,g in groups(first(u[o:,sel])):
            h=2*e+2
            if h>n-o:continue
            ii=sel[g]
            u[o:,ii],v[:n-o,ii]=local(u[o:,ii],v[:n-o,ii],e,c,id[ii],False)
            cursor[ii]+=h
    return u,v,cursor

def decode(u,v,r,c,id):
    n=len(u)
    for o,e,ii in reversed(parse(u[:r])):
        u[o:,ii],v[:n-o,ii]=local(u[o:,ii],v[:n-o,ii],e,c,id[ii],True)
    assert (v[0]==1).all()
    tri(u,v,True,c,id,'encode',True)
    return np.vstack((u,v[1:]))

def grow(a,b,d,e,c,id,inv):
    # a is kept, b ^= (a*d)[k:], d <- (a*d)[:k].
    k=e+2
    if len(a)==1:
        assert (a[0]==1).all() and len(b)==0
        return
    if inv:tri(d,a,True,c,id,'synthesis')
    product_band(b,d,a,k,c,id,'synthesis')
    if not inv:tri(d,a,False,c,id,'synthesis')

def synth(t,c,id,rev=False,carry=None):
    """Replace (t,1) by (F,G), or by (F,p) for rev=True.
    If carrying boundary words, simultaneously recover chi in their places.
    """
    seed=np.ones((1,t.shape[1]),np.int32)
    w=np.vstack((t,seed) if rev else (seed,t))
    todo=parse(t)
    for o,e,ii in (reversed(todo) if rev else todo):
        k=e+2
        h=k+e
        base=o+h if rev else 0
        m=(len(t)-o-h if rev else o)//2
        ti=o if rev else 2*m+1
        z=w[ti:ti+e,ii]
        assert not z.any()
        d=w[ti+e:ti+h,ii]
        a=w[base:base+m+1,ii]
        b=w[base+m+1:base+2*m+1,ii]
        if carry is not None:
            assert rev
            ix=len(carry)-o
            q=carry[:ix,ii]
            tri(q[:ix-e],a,True,c,id[ii],'carrier',unit=(m==0),start=ix-h)
        grow(a,b,d,e,c,id[ii],False)
        D=np.vstack((d,b))
        if carry is not None:
            if e:tri(q,D,True,c,id[ii],'carrier',start=ix-e)
            carry[:ix,ii]=q
        t0=o if rev else 0
        w[t0:t0+2*m+h+1,ii]=np.vstack((D,z,a))
    return w

def unsynth(w,c,id,rev=False,carry=None):
    """Parse by ord(second row). Last ordinary block needs no flags."""
    w=w.copy()
    r=len(w)-1
    pending=np.full(w.shape[1],r,np.int32)
    for size in range(r,0,-2):
        sel=np.flatnonzero(pending==size)
        if not len(sel):continue
        t0=r-size if rev else 0
        split=t0+size//2+1
        for e,g in groups(first(w[split:t0+size+1,sel])):
            k=e+2
            h=e+k
            m=(size-h)//2
            assert m>=0
            ii=sel[g]
            D=w[t0:split,ii]
            d=D[:k]
            b=D[k:]
            z=w[split:split+e,ii]
            a=w[split+e:t0+size+1,ii]
            assert D[0].all() and a[0].all()
            if carry is not None:
                assert rev
                ix=len(carry)-t0
                q=carry[:ix,ii]
                if e:tri(q,D,False,c,id[ii],'carrier',start=ix-e)
            grow(a,b,d,e,c,id[ii],True)
            if carry is not None:
                tri(q[:ix-e],a,False,c,id[ii],'carrier',unit=(m==0),start=ix-h)
                carry[:ix,ii]=q
            w[t0:t0+size+1,ii]=np.vstack((z,d,a,b) if rev else (a,b,z,d))
            pending[ii]-=h
    assert not pending.any()
    assert (w[-1 if rev else 0]==1).all()
    return w[:-1] if rev else w[1:]


def joint(x,F,n,c,id,undo):
    """[chi_0:n | B_{n-1:}] <-> [0 | F B]. Only one boundary band.
    lambda = (F chi) mod z^n = 1+z*(B mod z^{n-1}).
    """
    chi=x[:n]
    top=x[n:]
    m=len(F)-1
    # The upper rows may be calculated before changing chi.
    def high():
        q=0
        # Direct F^2 chi at degrees n and up.
        for i in range(1,len(F)):
            lo=max(0,n-2*i)
            hi=min(n,len(x)-2*i)
            if hi>lo:
                x[2*i+lo:2*i+hi]^=mul(sq(F[i]),chi[lo:hi])
                q+=hi-lo
        c.add(id,'join',q,q=q)
        # Truncation repair. D_l=[F chi]_{n+l}, streamed through one
        # temporary accumulator, explicitly recomputed to restore zero.
        for l in range(min(m,len(top))):
            a=F[l+1:]
            b=chi[n-len(a):][::-1]
            z=accum(mul(a,b))
            d=min(len(F),len(top)-l)
            top[l:l+d]^=mul(F[:d],z)
            z^=accum(mul(a,b))
            assert not z.any()
            c.add(id,'boundary',2*len(a)+d)
    if not undo:
        tri(top,F,False,c,id,'join')
        high()
    else:
        assert not chi[0].any()
        chi[:len(F)]^=F
    for p in (0,1):
        tri(chi[p::2],F,undo,c,id,'join',power=True)
    c.add(id,'join',x=len(F))
    if undo:
        high()
        tri(top,F,True,c,id,'join')
    else:
        chi[:len(F)]^=F
        assert not chi[0].any()

def project(B,F,p,n,c,id):
    """XOR z^{-n} p mod F on B, including deficient F. Restore p.
    One stride f by a triangular solve and a reversed triangular product.
    """
    m=len(p)
    for f,ii in groups(m-first(F[::-1])):
        sel=id[ii]
        if f==0:
            c.event('constant_F',sel)
            continue
        a=F[:f+1,ii]
        v=p[:,ii]
        if f<m:
            c.event('defective_F',sel)
            invlead=I[a[f]]
            for i in range(m-1,f-1,-1):
                v[i]=mul(invlead,v[i])
                v[i-f:i]^=mul(a[:f],v[i])
            c.add(sel,'project',f*(m-f),m-f,1)
        w=v[:f]
        full,t=divmod(n,f)
        for _ in range(full):
            tri(w,a,True,c,sel,'project')
            tri(w[::-1],a[::-1],False,c,sel,'project')
        if t:
            left=I[a[0]]
            for _ in range(t):
                w[0]=mul(left,w[0])
                w[1:]^=mul(a[1:f],w[0])
                w[0]=mul(a[f],w[0])
                w[:]=np.roll(w,-1,axis=0)
            c.add(sel,'project',t*(f-1),2*t,1)
        B[:f,ii]^=w
        c.add(sel,'project',x=f)
        if t:
            right=I[a[f]]
            for _ in range(t):
                w[:]=np.roll(w,1,axis=0)
                w[0]=mul(right,w[0])
                w[1:]^=mul(a[1:f],w[0])
                w[0]=mul(a[0],w[0])
            c.add(sel,'project',t*(f-1),2*t,1)
        for _ in range(full):
            tri(w[::-1],a[::-1],True,c,sel,'project')
            tri(w,a,False,c,sel,'project')
        if f<m:
            for i in range(f,m):
                v[i-f:i]^=mul(a[:f],v[i])
                v[i]=mul(a[f],v[i])
            c.add(sel,'project',f*(m-f),m-f)
        eq(v,p[:,ii])

def power_lift(x,a,undo,c,id,tag):
    """1+z^a x -> (1+z^a x)^255 in the ring modulo z^{a+len(x)}.
    The whole map is involutive here. Reverse the actual triangular layers.
    """
    assert a>=1 and len(x)<=70 and 256*a>=len(x)+a
    L=len(x)
    for k in ((16,4,2) if undo else (2,4,16)):
        lo=(k-1)*a
        if lo>=L:continue
        M=X=0
        for i in (range(lo,L) if undo else range(L-1,lo-1,-1)):
            if (i-lo)%k==0:
                u=x[(i-lo)//k]
                for _ in range(k.bit_length()-1):u=sq(u)
                x[i]^=u
                X+=1
            r=i-k*a
            if r>=0:
                n=r//k+1
                u=x[:n]
                for _ in range(k.bit_length()-1):u=sq(u)
                x[i]^=accum(mul(u,x[r::-k]))
                M+=n
        c.add(id,tag,M,q=(M+X)*(k.bit_length()-1),x=X)

def shear(B,G,delta,undo,c,id):
    """B -> B/(1+z^(delta+2) G B), without a general series division."""
    for e,ii in groups(first(G)):
        assert e<len(G)
        a=delta+2+e
        if a>=len(B):continue
        g=G[e:,ii]
        b=B[:,ii]
        sel=id[ii]
        tri(b,g,False,c,sel,'shear_basis')
        power_lift(b,a,undo,c,sel,'shear')
        tri(b,g,True,c,sel,'shear_basis')
        B[:,ii]=b

def single(x,e,undo,c,id,tag):
    """A sole oversize jump at a seam, or the last short leaf."""
    z=x[e:]
    assert z[0].all()
    z[0]=I[z[0]]
    z[1:]=mul(z[1:],z[0])
    power_lift(z[1:],1,undo,c,id,tag)
    z[1:]=mul(z[1:],z[0])
    c.add(id,tag,s=2*(len(z)-1),v=1)

def splice(t,q,ext,n,c,id,undo):
    """Logical ports forward [t|0^delta][q][extra] -> [t|0^delta][R_tail].
    Backward starts on actual tape prefix and recovered suffix only.
    """
    r=len(t)
    delta=n-r
    m=r//2
    assert r>0 and delta>=0
    if not undo:
        fp=synth(t,c,id,True,q)
        F=fp[:m+1]
        z=np.vstack((q,ext))
        joint(z,F,n,c,id,False)
        B=z[1:]
        project(B,F,fp[m+1:],n,c,id)
        t=unsynth(fp,c,id,True)
    else:B=ext.copy()
    fg=synth(t,c,id)
    F=fg[:m+1]
    G=fg[m+1:]
    if undo:tri(B,F,True,c,id,'out')
    shear(B,G,delta,undo,c,id)
    if not undo:tri(B,F,False,c,id,'out')
    t=unsynth(fg,c,id)
    if not undo:
        return np.vstack((t,np.zeros((delta,t.shape[1]),np.int32),B))
    fp=synth(t,c,id,True)
    F=fp[:m+1]
    project(B,F,fp[m+1:],n,c,id)
    z=np.vstack((np.zeros((1,t.shape[1]),np.int32),B))
    joint(z,F,n,c,id,True)
    t=unsynth(fp,c,id,True,z[:n])
    return np.vstack((t,np.zeros((delta,t.shape[1]),np.int32),z))


def action_groups(z,off,o,c,back):
    """Route by the first nonzero in the only live representation.
    Stop has no incomplete block. The ordinary split is the largest even n
    with n <= N/2. Whole blocks fit, or there is one partial seam.
    """
    N=len(z)-o
    n=2*(N//4)
    sel=np.flatnonzero(off==o)
    if not len(sel):return
    s=z[o:,sel]
    order=first(s)
    stop=order==N
    if np.any(stop):
        ii=sel[stop]
        c.event('zero_suffix',ii)
        c.event('zero_words_'+str(N),ii)
        off[ii]=len(z)
    assert np.all(2*order[~stop]+2<=N)
    direct=(~stop)&(2*order+2>n)
    for e,g in groups(order[direct]):
        ii=sel[direct][g]
        h=2*e+2
        tag='leaf' if N==2 else 'large_jump'
        c.event(tag,ii)
        c.event('single_length_'+str(N-e),ii)
        off[ii]+=h
        yield ('single',ii,e,tag)
    ii=sel[~(stop|direct)]
    if not len(ii):return
    s=z[o:,ii]
    if back:
        rvec=np.zeros(len(ii),np.int32)
        for k in range(0,n,2):
            where=np.flatnonzero(rvec==k)
            if not len(where):continue
            ell=first(s[k:n,where])
            h=2*ell+2
            fits=h<=n-k
            rvec[where[fits]]+=h[fits]
        u=s[:n]
    else:
        u,v,rvec=encode(s,n,c,ii)
    assert (rvec>0).all()
    for r,ind in groups(rvec):
        tail=u[r:n,ind]
        flags=np.any(tail!=0,axis=0)
        for retry,gg in groups(flags):
            jj=ind[gg]
            ix=ii[jj]
            a=r if retry else n
            off[ix]+=r
            c.event('split',ix)
            c.event('split_n'+str(a)+'_r'+str(r),ix)
            if retry:c.event('seam_retry',ix)
            if back:
                yield ('back',ix,n,r,a)
            else:
                y=u[:,jj]
                q=v[:,jj]
                left=s[2*n-1:,jj]
                if retry:
                    c.probing=True
                    raw=np.vstack((decode(y,q,r,c,ix),left))
                    c.probing=False
                    eq(raw,s[:,jj])
                    y,q,hit=encode(raw,a,c,ix)
                    assert (hit==r).all()
                    left=raw[2*a-1:]
                assert not y[r:].any()
                yield ('front',ix,a,r,y,q,left)

def forward(raw,c):
    z=raw.copy()
    off=np.zeros(z.shape[1],np.int32)
    for o in range(0,len(z),2):
        for act in action_groups(z,off,o,c,False):
            typ,ix=act[:2]
            if typ=='single':
                e,tag=act[2:]
                part=z[o:,ix]
                single(part,e,False,c,ix,tag)
                z[o:,ix]=part
            else:
                a,r,y,q,left=act[2:]
                z[o:,ix]=splice(y[:r],q,left,a,c,ix,False)
    assert np.all(off==len(z))
    return z

def backward(t,c):
    # Rebuild the CPU batch order solely from the tape, without degrees,
    # pivots, intermediate rows, or information from the preceding pass.
    z=t.copy()
    off=np.zeros(z.shape[1],np.int32)
    jobs=[]
    for o in range(0,len(z),2):
        for act in action_groups(z,off,o,c,True):
            jobs.append((o,act))
    assert np.all(off==len(z))
    for o,act in reversed(jobs):
        typ,ix=act[:2]
        if typ=='single':
            e,tag=act[2:]
            p=z[o:,ix]
            single(p,e,True,c,ix,tag)
            z[o:,ix]=p
        else:
            n,r,a=act[2:]
            assert not z[o+r:o+a,ix].any()
            src=splice(z[o:o+r,ix],None,z[o+a:,ix],a,c,ix,True)
            u=src[:a]
            v=src[a:2*a]
            raw=np.vstack((decode(u,v,r,c,ix),src[2*a:]))
            if a!=n:
                c.probing=True
                y,q,hit=encode(raw,n,c,ix)
                c.probing=False
                assert (hit==r).all() and (y[r:]!=0).any(axis=0).all()
                restored=decode(y,q,r,c,ix)
                eq(restored,raw[:2*n-1])
                raw[:2*n-1]=restored
            z[o:,ix]=raw
    return z

def load_raw(rows,p,sl):
    # Reconstruct the archived RAW input, independently of the extractor.
    F=rows[sl,:36].T[::-1].astype(np.int32)
    P=p[sl].T[::-1].astype(np.int32)
    return j.ag.solve(j.cut(P,70),F,70)


def reciprocal_profile(t,counts):
    """Count conventional suffix inversions by parsing the actual tape.
    This is cost accounting, not an extra oracle for any candidate step.
    """
    ovec=np.zeros(t.shape[1],np.int32)
    for o in range(0,len(t),2):
        ix=np.flatnonzero(ovec==o)
        if not len(ix):continue
        for e,g in groups(first(t[o:,ix])):
            if o+e==len(t):continue
            assert o+2*e+2<=len(t)
            counts[len(t)-o-e]+=len(g)
            ovec[ix[g]]+=2*e+2

def direct_count(counts):
    # For 1+z*x at precision length the free part has length length-1.
    m=s=v=f=x=0
    for length,n in counts.items():
        v+=n
        s+=2*(length-1)*n
        for k in (2,4,16):
            for i in range(k-1,length-1):
                products=1+(i-k)//k if i>=k else 0
                linear=int((i-k+1)%k==0)
                m+=products*n
                f+=(products+linear)*(k.bit_length()-1)*n
                x+=(products+linear)*n
    return dict(unit_length_histogram=dict(sorted(counts.items())),each_direction=compact([m,s,v,f,x]),
                scope='Exact arithmetic count from the true block lengths for repeated normalized 3,5,17 suffix inversion. Only the regular witness reruns this comparator end to end.')

def direct_example(s,t):
    id=np.array([0],np.int32)
    a=Costs(1)
    b=Costs(1)
    x=s.copy()
    for o in range(0,70,2):single(x[o:],0,False,a,id,'direct')
    eq(x,t)
    for o in range(68,-1,-2):single(x[o:],0,True,b,id,'direct')
    eq(x,s)
    counts=Counter()
    reciprocal_profile(t,counts)
    answer=direct_count(counts)['each_direction']
    assert answer==compact(a.rows[0])==compact(b.rows[0])
    assert answer['products']==23900 and answer['inversion']==35
    return answer

def transposed(events):
    # Certify the tensor of each distinct d*J update on a complete basis.
    # This alternative schedule only changes the local bilinear product.
    direct=rank=0
    shapes=[]
    for name,calls in sorted(events.items()):
        if not name.startswith('band_'):continue
        L,e=map(int,name.split('_')[1:])
        k=e+2
        w=L-2*e-2
        u=w+k-1
        assert w>0 and u==L-e-1
        direct+=calls*k*w
        rank+=calls*u
        V=np.ones((u,u),np.int32)
        points=np.arange(u,dtype=np.int32)
        for i in range(1,u):V[i]=mul(V[i-1],points)
        A=np.hstack((V,np.eye(u,dtype=np.int32)))
        for i in range(u):
            j0=i+np.flatnonzero(A[i:,i])[0]
            A[[i,j0]]=A[[j0,i]]
            A[i]=mul(A[i],I[A[i,i]])
            col=A[:,i:i+1].copy()
            col[i]=0
            A^=mul(col,A[i])
        eq(A[:,:u],np.eye(u,dtype=np.int32))
        inverse=A[:,u:]
        for j0 in range(k):
            # One monomial of d reversed, all basis vectors of J[1:].
            weighted=mul(V[:w],V[j0])
            actual=np.bitwise_xor.reduce(mul(weighted[:,:,None],inverse[None,:,:]),axis=1)
            eq(actual,np.eye(u,dtype=np.int32)[j0:j0+w])
        shapes.append([L,e,int(calls),k*w,u])
    return dict(order='L,e,calls,schoolbook,transposed',by_shape=shapes,
                direct_mac=direct,transposed_products=rank,
                certificate='All basis pairs for every distinct band. Public linear maps not priced. Includes retried windows.')

def separate_bound(case):
    # This is deliberately about a *specified* factorization and tariff.
    # Each counted submap has to work on its generic operands at its own
    # cut with no nonlinear side information. See REPORT for the witnesses.
    N=70
    stages=Counter()
    schedule=[]
    while N>2:
        n=2*(N//4)
        b=N-n
        m=n//2
        a=m*(m-1)//2
        assert case['events']['split_n%d_r%d'%(n,n)]>=1
        stages.update(dict(encode=n-1,update=2*a,synthesis=4*a,
                           join=n-1,project=8*m,out=b,shear_basis=2*b if m>=2 else 0))
        schedule.append([N,n,b,m])
        N=b
    assert {k:v for k,v in case['events'].items() if k.startswith('split_n')}==dict(Counter('split_n%d_r%d'%(a[1],a[1]) for a in schedule))
    for direction in ('forward','backward'):
        for name,val in stages.items():
            assert val<=case[direction]['stages'][name]['products']
    cost=sum(stages.values())
    ceiling=139803.425
    assert 2*42*cost>ceiling
    return dict(model='Separated generic stages only, one nonlinear word at >=42 T, no nonlinear reuse across the specified cuts.',
                regular_index=case['weighted_index'],splits_N_n_b_m=schedule,
                per_direction=dict(stages),per_direction_floor_words=cost,
                both_floor_T_if_42=2*42*cost,remaining_all_missing_T_strict=ceiling,
                excludes='These are not universal circuit lower bounds or savings. No price assigned to omitted stages.')

def compact(v):
    return {k:int(n) for k,n in zip(OPS,v)} | dict(products=int(v[0]+v[1]))
def meter(by,rows):
    assert np.array_equal(by.sum(axis=0),rows.sum(axis=0))
    products=rows[:,0]+rows[:,1]
    return dict(total=compact(by.sum(axis=0)),
                min_products=int(products.min()),max_products=int(products.max()),
                stages={tag:compact(v) for tag,v in zip(TAGS,by) if v.any()})
def sha(x):
    return hashlib.sha256(j.canonical_bytes(x)).hexdigest()

def regular_case(s,t,index):
    # Independent rerun from this one raw input. No guessed support or jump.
    c=Costs(1)
    b=Costs(1)
    eq(forward(s,c),t)
    eq(backward(t,b),s)
    if c.events['defective_F'] or c.events['constant_F']:return None
    assert (t[::2]!=0).all() and c.events==b.events
    assert not c.events['large_jump'] and not c.events['seam_retry']
    return dict(weighted_index=index,bands=transposed(c.events),
                repeated_reciprocal_each_direction_checked=direct_example(s,t),
                tape_sha256=sha(t),raw_sha256=sha(s),events=dict(c.events),
                forward=meter(c.by,c.rows),backward=meter(b.by,b.rows))

def cohort(rows,p,name,start,N):
    old=j.read(ROUND/'receipts'/'double35.json')['VERIFIED']['cohorts'][name]
    downstream=j.read(ROUND/'receipts'/'idle35.json')['VERIFIED']['cohorts'][name]
    hs={k:hashlib.sha256() for k in ('moments','quotients','supported_tape',
          'reversal_with_leading_zeros','padded_DP','recovered','all_padded_DP')}
    fwd=np.zeros((N,len(OPS)),np.int32)
    ret=np.zeros_like(fwd)
    ca=np.zeros((len(TAGS),len(OPS)),np.int64)
    cb=np.zeros_like(ca)
    ev=Counter()
    refstats=Counter()
    direct=Counter()
    degrees=Counter()
    good=0
    full=None
    for i in range(0,N,4096):
        end=min(i+4096,N)
        sl=slice(start+i,start+end)
        S=load_raw(rows,p,sl)
        c=Costs(end-i)
        b=Costs(end-i)
        t=forward(S,c)
        x=backward(t,b)
        eq(x,S)
        assert c.events==b.events
        ev.update(c.events)
        fwd[i:end]=c.rows
        ret[i:end]=b.rows
        ca+=c.by
        cb+=b.by
        # The independent reference and its idle alignment are checked only
        # after both directions of the candidate have run.
        target,m=oracle.paired(S,refstats)
        eq(t,target)
        reciprocal_profile(t,direct)
        rev,dp,ok,doubles,k=idle.form(t)
        eq(k,m)
        eq(dp,np.hstack((rows[sl,:36],p[sl])).T)
        good+=int(ok.sum())
        degrees.update(map(int,k))
        for a,g in groups(k):
            assert not t[2*a:,g].any()
        if full is None and name=='weighted':
            for j0 in np.flatnonzero((t[::2]!=0).all(axis=0)):
                full=regular_case(S[:,j0:j0+1],t[:,j0:j0+1],int(i+j0))
                if full is not None:
                    assert compact(c.rows[j0])==full['forward']['total']
                    assert compact(b.rows[j0])==full['backward']['total']
                    break
        for key,z in zip(hs,(S,t,t[:,ok],rev[:,ok],dp[:,ok],x,dp)):
            hs[key].update(j.canonical_bytes(z))
    hashes={k:h.hexdigest() for k,h in hs.items()}
    for key in ('moments','quotients','supported_tape'):
        assert hashes[key]==old['hashes'][key]
    assert hashes['moments']==hashes['recovered']
    assert good==old['supported']==downstream['linked']
    for key in downstream['hashes']:
        if key in hashes:assert hashes[key]==downstream['hashes'][key]
    assert dict(refstats)==old['stats']
    assert sum(degrees.values())==N
    assert ev['zero_suffix']==N-degrees[35]
    print('VERIFIED',name,N,hashes['quotients'],int((fwd[:,:2]).sum()),int((ret[:,:2]).sum()),flush=True)
    assert sum(direct.values())==sum(refstats.values())
    band=transposed(ev)
    return dict(rows=N,hashes=hashes,idle35_compatible=good,
        all_DP_checked=N,jumps=dict(refstats),support=dict(degrees),
        repeated_reciprocal_by_block=direct_count(direct),
        bands_each_direction=band,routing={k:v for k,v in ev.items() if not k.startswith('band_')},forward=meter(ca,fwd),backward=meter(cb,ret),
        failed_tape=0,failed_raw=0,failed_DP=0),full

def dump(name,d):
    Path(name).write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def main():
    rows,p=j.data()
    assert rows.shape==(103078,106) and p.shape==(103078,35)
    assert not rows.flags.writeable and not p.flags.writeable
    cohorts={}
    ref=j.read(ROUND/'receipts'/'terminal35.json')['VERIFIED']
    for name,i,n in [('historical',0,14),('directed',14,664),('weighted',678,102400)]:
        out,regular=cohort(rows,p,name,i,n)
        cohorts[name]=out
    assert regular is not None
    print('VERIFIED regular',regular['weighted_index'],regular['forward']['total'],regular['backward']['total'],flush=True)
    verified=dict(scope='Word arithmetic only, public fixed 70-moment DQI task. References are outside the cost ledger.',
        inputs=dict(D_fixture_sha256=ref['fixture_sha256'],P_fixture_sha256=ref['P_sha256'],
            source='Read-only D*,P* maps in arch_09. Recover raw S from rev(P*)/rev(D*) mod z^70. Require double35 raw hashes.',
            check_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
        arithmetic='Counts by executed branch. Accumulations x ^= a*b, nonzero scalings, scalar inversions, Frobenius squarings and word XOR including accumulations. Excludes parsing, permutations and temporary cleanup below the field interface.',
        cohorts=cohorts,regular_35=regular,
        live_layout='70 input words plus a scale head and a seed for synthesis. One streamed accumulator at the truncated join. Control, inverse and arithmetic scratch below word level are not allocated.')
    projected=dict(build=False,net_saving=None,full_T=None,peak_Q=None,HMR=None,new_score=None,
        missing=['Coherent branch scheduling and seam rollback, including long jumps and stop',
                 'Physical field kernels, inversions and ancilla allocation',
                 'HMR phases, end-to-end live width, scan and score'],
        conditional_bound=separate_bound(regular),
        ledger='Dynamic CPU paths are not a fixed coherent gate network.')
    dump('receipt.json',dict(VERIFIED=verified,PROJECTED=projected))
    dump('handoff.json',dict(member='max_adapt',build=False,net_saving=None,
        scope='70 raw moments to the paired coefficient tape, and back',
        verified=sum(r['rows'] for r in cohorts.values()),weighted=cohorts['weighted']['rows'],
        weighted_tape_sha256=cohorts['weighted']['hashes']['quotients'],
        weighted_recovered_sha256=cohorts['weighted']['hashes']['recovered'],
        receipt_sha256=hashlib.sha256(Path('receipt.json').read_bytes()).hexdigest(),
        regular_weighted_index=regular['weighted_index'],
        repeated_reciprocal_checked=regular['repeated_reciprocal_each_direction_checked'],
        local_transposed_products=regular['bands']['transposed_products'],
        conditional_bound=projected['conditional_bound'],
        regular_forward=regular['forward']['total'],regular_backward=regular['backward']['total'],
        next='Reduce or bypass the transition from the two live banks to the projected continuation.',
        missing=projected['missing'],peak_Q=None,full_T=None))
if __name__=='__main__':main()

