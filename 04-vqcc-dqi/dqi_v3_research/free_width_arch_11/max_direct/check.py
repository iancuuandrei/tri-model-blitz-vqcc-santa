# SPDX-License-Identifier: Apache-2.0
"""Direct word map for the fixed 70-moment public DQI instance.

Every logical lane is a column. CPU gathers batch equal branches. The live
formats below contain no execution trace, reference output or quotient tape.
No competition compiler, verifier, network, GPU or file back-end for scratch.
"""
from pathlib import Path
import sys
import hashlib
import json
from functools import cache
from collections import Counter
import numpy as np

LAB = Path(__file__).resolve().parents[2]
R9 = LAB / 'free_width_arch_09'
sys.path.insert(0, str(LAB / 'free_width_arch_10' / 'chair'))
import no_projection as j

mul, sq, inv = j.mul, j.sq, j.I
CATEGORIES = ('leaf', 'leaf_push', 'leaf_flip', 'cross', 'cross_push',
              'projection', 'boundary', 'seam', 'flip', 'basis', 'power',
              'final_F', 'merge')
OPS = ('madd', 'scale', 'inv', 'square', 'extra_xor', 'fast_madd')
CAP = 5
RIGHT_CAP = 5


def eq(a, b):
    assert a.shape == b.shape and np.array_equal(a,b), (a.shape,b.shape)


def split(n, level):
    # At most two waiting left polynomials, with <=5 pivots in a right leaf.
    assert n > CAP and level < 2
    return plan(n,level,RIGHT_CAP)[1]


def groups(a):
    for k in np.unique(a):
        yield int(k), np.flatnonzero(a == k)


def zeros(k, n):
    return np.zeros((k,n),np.int32)


def one(n):
    return np.ones((1,n),np.int32)


def first(x):
    if not len(x):
        return np.zeros(x.shape[1], np.int32)
    y = (x != 0)
    return np.where(y.any(axis=0), y.argmax(axis=0), len(x))


def total(x):
    return np.bitwise_xor.reduce(x,axis=0)


class Count:
    def __init__(self,n,fast=False,capture=None):
        self.by = np.zeros((len(CATEGORIES),len(OPS)),np.int64)
        self.rows = np.zeros((n,len(OPS)),np.int32)
        self.live = np.zeros(n,np.int32)
        self.events = Counter()
        self.units = Counter()
        self.fast = fast
        self.capture = capture
        self.regular = np.ones(n,bool)

    def add(self,ix,tag,m=0,s=0,v=0,q=0,x=0,f=None):
        t = np.array((m,s,v,q,x,m if f is None else f),np.int32)
        self.by[CATEGORIES.index(tag)] += t.astype(np.int64)*len(ix)
        self.rows[ix] += t

    def event(self,ix,key):
        self.events[key] += len(ix)
        if key!='gap_1':
            self.regular[ix] = False

    def peak(self,ix,level,seeds=1):
        self.live[ix] = np.maximum(self.live[ix],70+level+seeds)


def pow2(x,k):
    for _ in range(k.bit_length()-1):
        x = sq(x)
    return x


# A transposed Vandermonde plan for C[j] += sum_i x[i]*a[offset+j-i].
# With incomplete a, compare the cost of dropping zero columns with direct.
@cache
def vander(n):
    p = np.arange(n,dtype=np.int32)
    v = np.ones((n,n),np.int32)
    for i in range(1,n):
        v[i] = mul(v[i-1],p)
    a = np.hstack((v,np.eye(n,dtype=np.int32)))
    for i in range(n):
        k = i+int(np.flatnonzero(a[i:,i])[0])
        if i!=k:
            a[[i,k]] = a[[k,i]]
        a[i] = mul(a[i],inv[a[i,i]])
        b = a[:,i].copy()
        b[i] = 0
        a ^= mul(b[:,None],a[i])
    eq(a[:,:n],np.eye(n,dtype=np.int32))
    return v,a[:,n:]


def lin(a,x):
    return np.bitwise_xor.reduce(mul(a[:,:,None],x[None,:,:]),axis=1)


def apply_cross(a,x,y):
    # The a-window is already reversed for the Hankel convention a[i+j].
    p = len(x)
    n = len(y)+p-1
    assert len(a) == n
    v,vi = vander(n)
    y ^= lin(v[:len(y)],mul(lin(vi,a),lin(v[:p].T,x)))


@cache
def tri_cost(n,width):
    if n <= 1 or width <= 1:
        return 0
    k = n//2
    t = min(width-1,k)
    u = min(width-1,n-k)
    dense = sum(max(0,min(i,width-1)-i+k) for i in range(k,n))
    return (tri_cost(k,width)+tri_cost(n-k,width)+min(dense,t+u-1))


def tri_fast(x,a,back,diag):
    n = len(x)
    if n == 1 or len(a)==1:
        x[:] = mul(x,diag)
        return
    k = n//2
    l,r = x[:k],x[k:]
    t,u = min(len(a)-1,k),min(len(a)-1,n-k)
    tri_fast(l if back else r,a,back,diag)
    dense = sum(max(0,min(i,len(a)-1)-i+k) for i in range(k,n))
    if t+u-1 <= dense:
        co = zeros(t+u-1,x.shape[1])
        stop = min(len(co),len(a)-1)
        co[:stop] = a[1:1+stop]
        apply_cross(co,l[-t:][::-1],r[:u])
    else:
        for i in range(k,n):
            count = max(0,min(i,len(a)-1)-i+k)
            if count:
                x[i] ^= total(mul(x[k-count:k][::-1],a[i-k+1:i-k+1+count]))
    tri_fast(r if back else l,a,back,diag)


def tri(x,a,back,c,ix,tag):
    """Truncated product (downwards) or solve (upwards). Restore a_0."""
    n = len(x)
    assert a[0].all()
    if not n:
        return
    if c.capture:
        old = x.copy()
    diag = inv[a[0]] if back else a[0]
    m = sum(min(i,len(a)-1) for i in range(n))
    if c.fast:
        tri_fast(x,a,back,diag)
    else:
        for i in (range(n) if back else range(n-1,-1,-1)):
            t = min(i,len(a)-1)
            if not back:
                x[i] = mul(x[i],diag)
            if t:
                x[i] ^= total(mul(x[i-t:i][::-1],a[1:t+1]))
            if back:
                x[i] = mul(x[i],diag)
    if c.capture:
        c.capture(tag,(a[:n],),old,x)
    # a_0 can be inverted in its own slot before and after all scalings.
    c.add(ix,tag,m,s=n,v=2*int(back),f=tri_cost(n,len(a)))


def tail(b,a,d,c,ix,tag):
    """b ^= (a*d)[len(d):]. a[0] is not used."""
    n = len(b)
    if not n:
        return
    if c.capture:
        old = b.copy()
    k = min(n,len(d))
    m = k*n-k*(k-1)//2
    fast = min(m,n+k-1)
    if c.fast and fast<m:
        # First n coefficients of the product of the reversed operands.
        v,vi = vander(n+k-1)
        b[::-1] ^= lin(vi.T[:n],mul(lin(v[:n].T,a[:0:-1]),lin(v[:k].T,d[::-1][:k])))
    else:
        for i in range(k):
            b[:n-i] ^= mul(d[-1-i],a[1+i:])
    if c.capture:
        c.capture(tag,(a[1:],d[-k:]),old,b)
    c.add(ix,tag,m,f=fast)


def grow(a,b,d,back,c,ix,tag):
    """C(d) on (a,b), or peel the head in its own wires."""
    if len(a)==1:
        assert (a[0]==1).all() and not len(b)
        return
    if back:
        tri(d,a,True,c,ix,tag)
    tail(b,a,d,c,ix,tag)
    if not back:
        tri(d,a,False,c,ix,tag)


def pop(F,P,h,c,ix,tag):
    # P = [h-1 zeros | A]. The zero positions follow the moving digit.
    assert h>0 and h<=len(P) and not P[:h-1].any() and P[h-1].all()
    a,b,d = P[h-1:],F[h+1:],F[:h+1]
    grow(a,b,d,True,c,ix,tag)
    assert d[0].all()
    return a,b,d


def push(a,b,d,c,ix,tag):
    grow(a,b,d,False,c,ix,tag)
    return np.vstack((d,b)),np.vstack((zeros(len(d)-2,a.shape[1]),a))


def pour(F,P,A,B,limit,c,ix,tag,level):
    """Transfer blocks directly to the other pair until >= limit or empty.

    No list of blocks. The only inter-pair state is one digit in the input
    cells just vacated by pop. Return both pairs in one fixed array.
    """
    s = len(P)
    r = len(B)
    n = F.shape[1]
    if not r and limit>=s and s<=1:
        # One block, so reversal is the identity.
        assert not s or (P[-1]==1).all()
        return np.vstack((A,B,F,P)),np.full(n,s,np.int32)
    # At total length <=3 with empty receiver, one pair has nominal
    # length <=1. Omit its literal unit. Pop precedes push, so the donor
    # unit is exposed before the receiver first needs a nonconstant tail.
    c.peak(ix,level,1 if not r and limit>=s and s<=3 else 2)
    z = np.vstack((F,P,A,B))
    count = np.zeros(n,np.int32)
    for off in range(min(limit,s)):
        ids = np.flatnonzero(count==off)
        if not len(ids):
            continue
        l = s-off
        for ell,isub in groups(first(z[l+1:2*l+1,ids])):
            ii = ids[isub]
            h = ell+1
            q = l-h
            # The rank experiment regards pop+push as ONE transfer.
            cap = c.capture
            c.capture = None
            a,b,d = pop(z[:l+1,ii],z[l+1:2*l+1,ii],h,c,ix[ii],tag)
            u,v = push(z[2*l+1:2*l+2+r+off,ii],z[2*l+2+r+off:,ii],d,c,ix[ii],tag)
            c.capture = cap
            if cap:
                assert h==1
                cap(tag,(a,v),np.vstack((z[:l+1,ii],z[2*l+2+r+off:,ii])),np.vstack((b,u)))
            assert len(b)==q and len(v)==r+off+h
            z[:,ii] = np.vstack((a,b,u,v))
            count[ii] += h
    assert ((count>=limit)|(count==s)).all()
    return z,count


def flip(F,P,c,ix,tag,level):
    n = len(P)
    z,m = pour(F,P,one(len(ix)),zeros(0,len(ix)),n,c,ix,tag,level)
    assert (m==n).all() and (z[0]==1).all()
    return z[1:n+2],z[n+2:]


def power(x,a,back,c,ix,tag):
    """Triangular shear x/(1+z^a*x). Inverse runs the layers backwards."""
    n = len(x)
    assert a>=1 and 256*a>=a+n
    if c.capture and tag=='power':
        old = x.copy()
    ma = sqc = xa = 0
    for k in ((16,4,2) if back else (2,4,16)):
        lo = (k-1)*a
        for i in (range(lo,n) if back else range(n-1,lo-1,-1)):
            if (i-lo)%k==0:
                x[i] ^= pow2(x[(i-lo)//k],k)
                sqc += k.bit_length()-1
                xa += 1
            j0 = i-k*a
            if j0>=0:
                count = j0//k+1
                x[i] ^= total(mul(pow2(x[:count],k),x[j0::-k]))
                ma += count
                sqc += count*(k.bit_length()-1)
    if c.capture and tag=='power':
        c.capture(tag,(),old,x)
    c.add(ix,tag,ma,q=sqc,x=xa)


def digit(s,h,back,c,ix,tag):
    """One block, either <=10 active words or a strict seam crossing."""
    assert not s[:h-1].any() and s[h-1].all()
    c.units[tag+'_'+str(len(s)-h+1)] += len(ix)
    z = s[h-1:]
    if c.capture:
        old = z.copy()
    z[0] = inv[z[0]]
    if h==1 and len(z)==2:
        z[1] = mul(z[1],sq(z[0]))
        c.add(ix,tag,s=1,v=1,q=1)
    else:
        z[1:] = mul(z[1:],z[0])
        power(z[1:],1,back,c,ix,tag)
        z[1:] = mul(z[1:],z[0])
        c.add(ix,tag,s=2*(len(z)-1),v=1)
    if c.capture:
        c.capture(tag,(),old,z)
    return s[h-1:2*h],s[2*h:]


def pack(F,p,R,n):
    m = len(p)
    assert len(F)==m+1 and F[0].all() and len(R)==2*(n-m)
    assert not R[:n-m].any()
    return np.vstack((R[:n-m],F,R[n-m:],p))


def unpack(z,m):
    n = (len(z)-1)//2
    a = n-m
    F = z[a:n+1]
    p = z[n+1+a:]
    R = np.vstack((z[:a],z[n+1:n+1+a]))
    assert F[0].all() and not z[:a].any()
    return F,p,R


def leaf(s,n,c,ix,level,back):
    """A small base case. Keep one polynomial pair, never a tape."""
    c.peak(ix,level)
    N = len(ix)
    if not back:
        z = np.vstack((one(N),s))
        used = np.zeros(N,np.int32)
        for m in range(n):
            sel = np.flatnonzero(used==m)
            if not len(sel):
                continue
            start = 2*m+1
            for ell,g in groups(first(z[start:,sel])):
                ii = sel[g]
                h = ell+1
                if m+h>n:
                    continue
                d,b = digit(z[start:,ii],h,False,c,ix[ii],'leaf')
                cap = c.capture
                if cap:
                    old = np.vstack((d,z[m+1:start,ii]))
                c.capture = None
                f,p = push(z[:m+1,ii],z[m+1:start,ii],d,c,ix[ii],'leaf_push')
                c.capture = cap
                if cap:
                    cap('leaf_push',(z[:m+1,ii],),old,f)
                z[:,ii] = np.vstack((f,p,b))
                c.event(ix[ii],'gap_'+str(h))
                used[ii] += h
        for m,ii in groups(used):
            f,p = flip(z[:m+1,ii],z[m+1:2*m+1,ii],c,ix[ii],'leaf_flip',level)
            z[:,ii] = pack(f,p,z[2*m+1:,ii],n)
        return z
    z = s.copy()
    used = n-first(z[:n+1])
    for m,ii in groups(used):
        f,p,b = unpack(z[:,ii],m)
        f,p = flip(f,p,c,ix[ii],'leaf_flip',level)
        z[:,ii] = np.vstack((f,p,b))
    for m in range(n,0,-1):
        sel = np.flatnonzero(used==m)
        if not len(sel):
            continue
        for ell,g in groups(first(z[m+1:2*m+1,sel])):
            ii = sel[g]
            h = ell+1
            a,b,d = pop(z[:m+1,ii],z[m+1:2*m+1,ii],h,c,ix[ii],'leaf_push')
            x = np.vstack((zeros(ell,len(ii)),d,z[2*m+1:,ii]))
            digit(x,h,True,c,ix[ii],'leaf')
            z[:,ii] = np.vstack((a,b,x))
            c.event(ix[ii],'gap_'+str(h))
            used[ii] -= h
    assert not used.any() and (z[0]==1).all()
    return z[1:]


def shift(w,F,t,back,c,ix):
    """Multiply by z^-t in K[z]/F, or undo. No extra long polynomial."""
    if not t:
        return
    f = len(w)
    assert 0<t<=f and F[f].all()
    if back:
        w[:] = np.roll(w,t,axis=0)
        tri(w[:t][::-1],F[::-1],True,c,ix,'projection')
    else:
        tri(w[:t],F,True,c,ix,'projection')
    if f>t:
        if c.fast:
            apply_cross(F[1:f],w[:t][::-1],w[t:])
        else:
            for i in range(t):
                w[t:] ^= mul(w[i],F[t-i:f-i])
        c.add(ix,'projection',t*(f-t),f=f-1)
    if back:
        tri(w[:t],F,False,c,ix,'projection')
    else:
        tri(w[:t][::-1],F[::-1],False,c,ix,'projection')
        w[:] = np.roll(w,-t,axis=0)


def project(p,F,f,back,c,ix):
    """p -> [w | retained quotient] or inverse. f is read from F."""
    m = len(p)
    assert len(F)==f+1
    if f==0:
        return
    q,t = divmod(2*m,f)
    if not back:
        if f<m:
            lead = inv[F[f]]
            for i in range(m-1,f-1,-1):
                p[i] = mul(p[i],lead)
                p[i-f:i] ^= mul(F[:f],p[i])
            c.add(ix,'projection',f*(m-f),m-f,2)
        for _ in range(q):
            shift(p[:f],F,f,False,c,ix)
        shift(p[:f],F,t,False,c,ix)
    else:
        shift(p[:f],F,t,True,c,ix)
        for _ in range(q):
            shift(p[:f],F,f,True,c,ix)
        if f<m:
            for i in range(f,m):
                p[i-f:i] ^= mul(F[:f],p[i])
                p[i] = mul(p[i],F[f])
            c.add(ix,'projection',f*(m-f),m-f)


def boundary(F,p,x,delta,back,c,ix):
    """(R_partial, raw high) <-> E = F*raw_after_m + w, preserving p."""
    m = len(p)
    if not m:
        return
    for f,g in groups(m-first(F[::-1])):
        u,pg,z = F[:f+1,g],p[:,g],x[:,g]
        ig = ix[g]
        if f<m:
            c.event(ig,'defect_'+str(m-f))
        project(pg,u,f,False,c,ig)
        # w has degree <f; truncation here also covers a very short suffix.
        def add_w(b):
            t = min(len(b),f)
            b[:t] ^= pg[:t]
            c.add(ig,'seam' if len(b)!=len(z) else 'boundary',x=t)
        low = z[:2*delta]
        if not back:
            if delta:
                # The incomplete prefix is returned in residual coordinates.
                tri(low,u,True,c,ig,'seam')
                add_w(low)
                tri(low,u,True,c,ig,'seam')
            tri(z,u,False,c,ig,'boundary')
            add_w(z)
        else:
            add_w(z)
            tri(z,u,True,c,ig,'boundary')
            if delta:
                tri(low,u,False,c,ig,'seam')
                add_w(low)
                tri(low,u,False,c,ig,'seam')
        project(pg,u,f,True,c,ig)
        eq(pg,p[:,g])
        x[:,g] = z


def bridge(F,G,x,back,c,ix):
    """E <-> F E/(1+z^2 G E), without a second residual."""
    if not len(G):
        return
    if back:
        tri(x,F,True,c,ix,'final_F')
    for e,g in groups(first(G)):
        assert e<len(G)
        a = e+2
        if a>=len(x):
            continue
        b = G[e:,g]
        z = x[:,g]
        # Exactly one block iff G is a monomial of this prescribed degree.
        trivial = e+1==len(G)
        if trivial:
            assert (b==1).all()
        else:
            tri(z,b,False,c,ix[g],'basis')
        power(z,a,back,c,ix[g],'power')
        if not trivial:
            tri(z,b,True,c,ix[g],'basis')
        x[:,g] = z
    if not back:
        tri(x,F,False,c,ix,'final_F')


def solve(s,c,ix,level=0):
    """Return one normalized seed encoded with the in-place result."""
    n = len(s)//2
    assert len(s)==2*n and n<=35
    if n<=CAP:
        return leaf(s,n,c,ix,level,False)
    k = split(n,level)
    left = solve(s[:2*k],c,ix,level)
    z = np.vstack((left,s[2*k:]))
    used = k-first(left[:k+1])
    for m,ii in groups(used):
        f,p,low = unpack(z[:2*k+1,ii],m)
        x = np.vstack((low,z[2*k+1:,ii]))
        delta = k-m
        boundary(f,p,x,delta,False,c,ix[ii])
        f,g = flip(f,p,c,ix[ii],'flip',level)
        bridge(f,g,x,False,c,ix[ii])
        assert not x[:delta].any()
        if delta:
            c.event(ix[ii],'incomplete')
            spans = groups(first(x)+1)
        else:
            spans = [(0,np.arange(len(ii)))]
        for h,sub in spans:
            jj = ii[sub]
            t = m
            a,b,y = f[:,sub],g[:,sub],x[:,sub]
            if h and h<=n-m:
                assert h>delta
                d,y = digit(y,h,False,c,ix[jj],'cross')
                a,b = push(a,b,d,c,ix[jj],'cross_push')
                t += h
                c.event(ix[jj],'crossed')
                c.event(ix[jj],'gap_'+str(h))
            if t<k or t==n:
                a,b = flip(a,b,c,ix[jj],'merge',level)
                z[:,jj] = pack(a,b,y,n)
                continue
            assert k<=t<n
            right = solve(y,c,ix[jj],level+1)
            for u,sub2 in groups(n-t-first(right[:n-t+1])):
                kk = jj[sub2]
                A,B,R = unpack(right[:,sub2],u)
                r,count = pour(a[:,sub2],b[:,sub2],A,B,t,c,ix[kk],'merge',level)
                assert (count==t).all() and (r[0]==1).all()
                z[:,kk] = pack(r[1:t+u+2],r[t+u+2:],R,n)
    return z


def undo(z,c,ix,level=0):
    """Use only the current word state. Find the cut from the leading blocks."""
    n = (len(z)-1)//2
    assert len(z)==2*n+1
    if n<=CAP:
        return leaf(z,n,c,ix,level,True)
    k = split(n,level)
    out = zeros(2*n+1,len(ix))
    for w,ii in groups(n-first(z[:n+1])):
        F,P,R = unpack(z[:,ii],w)
        got,times = pour(F,P,one(len(ii)),zeros(0,len(ii)),k,c,ix[ii],'merge',level)
        for t,sub in groups(times):
            jj = ii[sub]
            u = w-t
            # First component is now precisely the right output.
            A,B = got[:u+1,sub],got[u+1:2*u+1,sub]
            f,g = got[2*u+1:2*u+2+t,sub],got[2*u+2+t:,sub]
            if t<k or t==n:
                assert not u and (A==1).all()
                x = R[:,sub]
            else:
                x = undo(pack(A,B,R[:,sub],n-t),c,ix[jj],level+1)
            if t>k:
                spans = groups(first(g)+1)
            else:
                spans = [(0,np.arange(len(jj)))]
            for h,sub2 in spans:
                kk = jj[sub2]
                m = t-h
                a,b,y = f[:,sub2],g[:,sub2],x[:,sub2]
                if h:
                    assert m<k<t
                    a,b,d = pop(a,b,h,c,ix[kk],'cross_push')
                    y = np.vstack((zeros(h-1,len(kk)),d,y))
                    digit(y,h,True,c,ix[kk],'cross')
                    c.event(ix[kk],'crossed')
                    c.event(ix[kk],'gap_'+str(h))
                delta = k-m
                if delta:
                    c.event(ix[kk],'incomplete')
                assert not y[:delta].any()
                bridge(a,b,y,True,c,ix[kk])
                a,b = flip(a,b,c,ix[kk],'flip',level)
                boundary(a,b,y,delta,True,c,ix[kk])
                out[:,kk] = np.vstack((pack(a,b,y[:2*delta],k),y[2*delta:]))
    return np.vstack((undo(out[:2*k+1],c,ix,level),out[2*k+1:]))


def unpack_final(z):
    """Only whole zero residuals are admissible at the public top level."""
    A = zeros(71,z.shape[1])
    for m,ii in groups(35-first(z[:36])):
        F,P,R = unpack(z[:,ii],m)
        assert not R.any()
        A[35-m:36,ii] = F[::-1]
        A[71-m:71,ii] = P[::-1]
    return A


def pack_final(dp):
    z = zeros(71,dp.shape[1])
    for h,ii in groups(first(dp[:36])):
        assert h<=35 and not dp[36:36+h,ii].any()
        z[:,ii] = pack(dp[h:36,ii][::-1],dp[36+h:,ii][::-1],zeros(2*h,len(ii)),35)
    return z


def raw(dp):
    # Independent reference-only triangular division. Never a candidate input oracle.
    return j.ag.solve(j.cut(dp[36:][::-1],70),dp[:36][::-1],70)


def work(dp,fast=False,capture=None):
    s = raw(dp)
    n = s.shape[1]
    a,b = Count(n,fast,capture),Count(n,fast)
    ix = np.arange(n)
    z = solve(s.copy(),a,ix)
    ans = unpack_final(z)
    eq(ans,dp)
    back = pack_final(ans)
    eq(z,back)
    restored = undo(back,b,ix)
    eq(restored,s)
    assert a.events==b.events and a.units==b.units
    eq(a.rows[:,[0,1,3,4,5]],b.rows[:,[0,1,3,4,5]])
    return s,ans,restored,a,b


def load_dp(rows,p,sl):
    return np.hstack((rows[sl,:36],p[sl])).T.astype(np.int32)



class Rank:
    """Binary affine ranks for exact local data read on a common real branch.
    Both directions are priced on identical transitions. No generic inputs.
    """
    def __init__(self,n):
        self.n = n
        self.summary = Counter()
        self.by = Counter()
        self.dig = hashlib.sha256()
        self.hist = Counter()

    def vectors(self,a):
        assert a.shape[1]==self.n
        t = np.ascontiguousarray(a,dtype='<u2').view(np.uint8)
        b = np.unpackbits(t.reshape(len(a),self.n,2),axis=2,bitorder='little')
        z = np.packbits(b[:,:,:12].transpose(0,2,1),axis=2,bitorder='little')
        return [int.from_bytes(line,'little') for line in z.reshape(-1,z.shape[-1])]

    @staticmethod
    def insert(space,vecs):
        for v in vecs:
            while v:
                i = v.bit_length()
                w = space.get(i)
                if w is None:
                    space[i] = v
                    break
                v ^= w

    def __call__(self,tag,controls,old,new):
        a,b = self.vectors(old),self.vectors(new)
        base = {self.n:(1<<self.n)-1}
        for z in controls:
            self.insert(base,self.vectors(z))
        both,ret = dict(base),dict(base)
        self.insert(both,a)
        f = len(both)
        self.insert(both,b)
        self.insert(ret,b)
        g = len(ret)
        rank = len(both)
        fw,bw = rank-f,rank-g
        op1,op2 = (fw+11)//12,(bw+11)//12
        self.summary.update(steps=1,bits_forward=fw,bits_backward=bw,
                            words_forward=op1,words_backward=op2)
        self.by[tag] += op1+op2
        self.hist[(tag,len(old),fw,bw)] += 1
        self.dig.update(json.dumps([tag,len(old),f,g,rank],separators=(',',':')).encode())

    def receipt(self):
        both = self.summary['words_forward']+self.summary['words_backward']
        return dict(columns=self.n,**dict(self.summary),words_both=both,
            by_stage_words_both=dict(self.by),sequence_sha256=self.dig.hexdigest(),
            histogram=[[tag,l,f,g,n] for (tag,l,f,g),n in sorted(self.hist.items())])


def profile(v):
    a = {k:int(m) for k,m in zip(OPS,v)}
    a['direct_products_and_scales'] = int(v[0]+v[1])
    a['fast_products_and_scales'] = int(v[5]+v[1])
    a['direct_xor_including_madd'] = int(v[4]+v[0])
    return a


def account(by,r,live):
    t = r[:,1]+r[:,5]
    eq(by.sum(axis=0),r.sum(axis=0))
    return dict(total=profile(r.sum(axis=0)),by_stage={k:profile(v) for k,v in zip(CATEGORIES,by) if v.any()},
                min_fast_products_and_scales=int(t.min()),max_fast_products_and_scales=int(t.max()),
                peak_logical_words=int(live.max()),word_peaks={str(n):len(x) for n,x in groups(live)})


def digest(x):
    return hashlib.sha256(x).hexdigest()


def proof(rows,p,indices):
    dp = load_dp(rows,p,indices)
    sample = Rank(len(indices))
    s,ans,bk,a,b = work(dp,capture=sample)
    assert a.events=={'gap_1':35*len(indices)}
    assert (a.rows==a.rows[0]).all() and (b.rows==b.rows[0]).all()
    cert = sample.receipt()
    cert['weighted_indices_sha256_u32le'] = digest(np.asarray(indices-678,dtype='<u4').tobytes())
    cert['sample_raw_sha256'] = digest(j.canonical_bytes(s))
    return cert

def aggregate(rows,p,name,start,n):
    old = j.read(R9/'receipts'/'double35.json')['VERIFIED']['cohorts'][name]
    dpold = j.read(LAB/'free_width_arch_10'/'max_adapt'/'receipt.json')['VERIFIED']['cohorts'][name]
    shapes = (len(CATEGORIES),len(OPS))
    ca,cb = np.zeros(shapes,np.int64),np.zeros(shapes,np.int64)
    fa,fb = np.zeros((n,len(OPS)),np.int32),np.zeros((n,len(OPS)),np.int32)
    l1,l2 = np.zeros(n,np.int32),np.zeros(n,np.int32)
    hh = {k:hashlib.sha256() for k in ('moments','all_padded_DP','recovered')}
    events,weight,units = Counter(),Counter(),Counter()
    regular = []
    for pos in range(0,n,4096):
        end = min(n,pos+4096)
        dp = load_dp(rows,p,slice(start+pos,start+end))
        s,ans,bk,a,b = work(dp)
        ca += a.by
        cb += b.by
        fa[pos:end],fb[pos:end] = a.rows,b.rows
        l1[pos:end],l2[pos:end] = a.live,b.live
        events.update(a.events)
        units.update(a.units)
        weight.update(map(int,35-first(ans[:36])))
        regular.extend(start+pos+np.flatnonzero(a.regular & (ans[0]!=0)))
        for h,x in zip(hh.values(),(s,ans,bk)):
            h.update(j.canonical_bytes(x))
    hashes = {k:h.hexdigest() for k,h in hh.items()}
    assert hashes['moments']==hashes['recovered']==old['hashes']['moments']
    assert hashes['all_padded_DP']==dpold['hashes']['all_padded_DP']
    gaps = {k.replace('gap_','jump_'):v for k,v in events.items() if k.startswith('gap_')}
    assert gaps==old['stats']
    assert max(l1.max(),l2.max())<=74
    print('VERIFIED',name,n,hashes['moments'],int(fa[:,[1,5]].sum()),int(fb[:,[1,5]].sum()),
          'regular',len(regular),'words',l1.max(),l2.max(),flush=True)
    return dict(rows=n,hashes=hashes,events=dict(events),support=dict(sorted(weight.items())),
        regular=len(regular),unit_lengths=dict(sorted(units.items())),forward=account(ca,fa,l1),backward=account(cb,fb,l2),
        failed_DP=0,failed_raw=0),np.array(regular,dtype=np.int32)


def one_example(rows,p,index):
    dp = load_dp(rows,p,slice(index+678,index+679))
    s,ans,bk,a,b = work(dp)
    s1,y1,r1,a1,b1 = work(dp,fast=True)
    eq(y1,ans)
    eq(s1,s)
    eq(r1,bk)
    eq(a.by,a1.by)
    eq(b.by,b1.by)
    assert a.events=={'gap_1':35}
    assert a.rows[0,1]+a.rows[0,5] == plan(35,0,RIGHT_CAP)[0]
    return dict(weighted_index=index,moments_sha256=digest(j.canonical_bytes(s)),
        DP_sha256=digest(j.canonical_bytes(ans)),fast_run=True,unit_lengths=dict(sorted(a.units.items())),
        forward=account(a.by,a.rows,a.live),backward=account(b.by,b.rows,b.live))


def dump(path,x):
    Path(path).write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')



def power_count(n,a):
    return sum(1+i//k for k in (2,4,16) for i in range(n-k*a))


def tri_size(n,w):
    return n+tri_cost(n,w)


def growth(n):
    return sum(min(2*i-1,i+1)+3 for i in range(1,n))


def leaf_size(n):
    return 3*growth(n)+1+sum(2*(2*i-1)+power_count(2*i-1,1) for i in range(2,n+1))


def splice_size(n,k):
    r = n-k
    L = 2*r
    return (3*growth(k)+growth(n)-growth(r)+8*tri_size(k,k+1)
            +2*tri_size(L,k+1)+2*int(k>1)*tri_size(L,k)+power_count(L,2))


@cache
def plan(n,level,cap):
    # All simple pivots and full polynomial degrees. The shape depends only
    # on the nominal length here. Support is never part of the choice.
    if n<=CAP:
        return leaf_size(n),0
    assert level<2
    low = 1 if level==0 else n-cap
    return min((plan(k,level,cap)[0]+plan(n-k,level+1,cap)[0]+splice_size(n,k),k)
               for k in range(low,n))


def tree(n,level,cap):
    if n<=CAP:
        return n
    k = plan(n,level,cap)[1]
    return [tree(k,level,cap),tree(n-k,level+1,cap)]


def lower_dp():
    # Pop/append as ONE atomic transition of the pair of polynomials.
    # A whole leaf may also be chosen for any n. No height constraint.
    def flip_cost(n):
        return n*(n+1) if n>1 else 0
    def push_cost(n):
        return (n-1)*(n+4)//2
    cases = {}
    for rate in (0,2,4,8):
        dp = [0]
        cuts = [0]
        for n in range(1,36):
            best = (push_cost(n)+flip_cost(n),0)
            for k in range(1,n):
                r = n-k
                bonus = rate*r if rate!=8 else (4+4*int(k>1))*r
                price = dp[k]+dp[r]+flip_cost(k)+k*(n+1)+bonus
                best = min(best,(price,k))
            dp.append(best[0])
            cuts.append(best[1])
        cases[str(rate)] = dict(words_each_direction=dp[-1],conditional_T_both=84*dp[-1],
                                by_length=dp[1:],cuts=cuts[1:])
    return cases

def design(rows,p):
    global RIGHT_CAP
    RIGHT_CAP = 3
    narrow = one_example(rows,p,99582)
    assert narrow['forward']['peak_logical_words']==narrow['backward']['peak_logical_words']==73
    RIGHT_CAP = 5
    main = one_example(rows,p,99582)
    assert main['forward']['peak_logical_words']==main['backward']['peak_logical_words']==74
    return main,dict(primary_tree=tree(35,0,5),narrow_tree=tree(35,0,3),
        optimization='Minimize interpolation products and scales for ordinary pivots with full prefix degrees. Leaf at n<=5. At most two waiting pairs. Cap 5 or 3 for the second right descent.',
        narrow_regular_only=narrow)


def main():
    rows,p = j.dw.data()
    assert rows.shape==(103078,106) and p.shape==(103078,35)
    assert not rows.flags.writeable and not p.flags.writeable
    example,plans = design(rows,p)
    print('VERIFIED regular',example['forward']['total'],example['backward']['total'],flush=True)
    cohorts = {}
    for name,start,n in [('historical',0,14),('directed',14,664),('weighted',678,102400)]:
        cohorts[name],regular = aggregate(rows,p,name,start,n)
    assert len(regular)>=1536
    cert = proof(rows,p,regular[:1536])
    print('RANK',cert['words_both'],cert['by_stage_words_both'],flush=True)
    source = j.read(R9/'receipts'/'terminal35.json')['VERIFIED']
    assert cert['words_both']*42 > 120000
    v = dict(scope='Direct reversible field-word map S -> (D*,P*) -> S, fixed public DQI benchmark only.',
        inputs=dict(readonly=True,D_fixture_sha256=source['fixture_sha256'],P_fixture_sha256=source['P_sha256'],
            check_sha256=digest(Path(__file__).read_bytes()),
            derivation='Independent division rev(P*)/rev(D*) mod z^70. Require double35 moments and max_adapt all_padded_DP hashes.'),
        counts='Direct: branch-specific field operations executed in both directions. Each division temporarily inverts the coefficient and restores it. Fast counts use additive Vandermonde factorizations; separately executed on the regular witness.',
        width='70 payload words + one unit per suspended left child (at most two) + up to two active seeds. No additional arrays in the logical state. Arithmetic scratch below a word operation, controls and routing are unspecified.',
        normalization='Exact reference scale, no rescaling or hidden normalization channel.',
        cohorts=cohorts,regular_35=example,local_binary_rank=cert,plans=plans)
    all_trees = lower_dp()
    pr = dict(build=False,net_saving=None,full_T=None,peak_Q=None,HMR=None,new_score=None,
        conditional_42T=dict(lower_bound_both=42*cert['words_both'],target_both=120000,
            assumptions='Fixed locally isolated transitions of this implementation. Each transition can read only its listed controls and current segment; no nonlinear result carried across boundaries. At most 12 new affine dimensions per nonlinear primitive at >=42 T per primitive.'),
        generic_split_DP=dict(cases=all_trees,
            assumptions='Generic independent ports of each transfer (one pop and append), leaf append and two F triangular maps. No carried nonlinear intermediates. Each nonlinear word yields <=12 dimensions and costs >=42 T. Unrestricted binary trees, no projection or reciprocal price. Rates 0,2,4,8 credit zero, one, two F stages, or also both g basis changes when k>1.'),
        missing=['Coherent routing, occupancy and degree tests including long jumps',
                 'Physical field kernels, scratch and cleanup, HMR signs and global phase',
                 'Connection to the terminal, scan, full gate count and score'])
    dump('receipt.json',dict(VERIFIED=v,PROJECTED=pr))
    dump('handoff.json',dict(member='max_direct',build=False,net_saving=None,full_T=None,peak_Q=None,
        verified=103078,weighted=102400,directed=664,historical=14,
        receipt_sha256=digest(Path('receipt.json').read_bytes()),
        scope=v['scope'],weighted_hashes=cohorts['weighted']['hashes'],
        regular_weighted_index=example['weighted_index'],regular_forward=example['forward']['total'],
        regular_backward=example['backward']['total'],logical_word_peak=74,
        regular_fast_products_scales_both=2*plan(35,0,5)[0],
        weighted_gap_2=cohorts['weighted']['events']['gap_2'],
        weighted_crossed=cohorts['weighted']['events']['crossed'],
        conditional_42T=pr['conditional_42T'],missing=pr['missing'],
        generic_split_lower_42T_both=all_trees['4']['conditional_T_both'],
        narrow_witness_products_scales_per_direction=plan(35,0,3)[0],narrow_witness_words=73,
        next='Bypass the pop/append transfer at merges, or combine both F actions with it. Free projection alone does not close the generic split bound.'))


if __name__ == '__main__':
    main()

