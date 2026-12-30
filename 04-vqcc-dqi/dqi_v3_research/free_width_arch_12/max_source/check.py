# SPDX-License-Identifier: Apache-2.0
r"""Fixed public DQI benchmark. Reversible word-level input and inverse.
17 complete Hermite pairs, one real jet, reciprocal scale fed into synthesis.
Original adaptation of the rational chart in source76/stack/fixed_input/src/
dqi_v8/v8_model.py (S. A. Ali et al., Apache-2.0). No circuit generation.
From this directory with the CPU prefix: python -I -B ..\guard.py check.py
"""
from pathlib import Path
from collections import Counter
import hashlib, json, importlib.util, sys
import numpy as np

HERE = Path(__file__).resolve().parent
LAB = HERE.parents[1]
sys.path.insert(0,str(LAB/'free_width_arch_11'/'chair'))
import fold as j
W = np.int32
R = j.ref.sqrt_table
M, sq, iv = j.mul, j.sq, j.I
C = 2048
# 17 different separable places, none at a benchmark support point.
T = np.arange(0,34,2,dtype=W)
K = C ^ T ^ sq(T)
assert len(set(K)) == 17
SLOTS = np.repeat(K,2)
def z(r,w):
    return np.zeros((r,w),W)

def eq(x,y):
    if not np.array_equal(x,y):
        raise AssertionError((x.shape, y.shape, np.argwhere(x!=y)[:4].tolist()))

def count(x):
    return int(np.count_nonzero(x))

def kprod(a,b):
    # In the basis 1, theta with theta^2=theta+2048.
    u = M(a[0],b[0])
    return np.array([u ^ M(C,M(a[1],b[1])),u ^ M(a[0]^a[1],b[0]^b[1])])

def know(a):
    assert (a[0]|a[1]).all()

def kinv(a):
    know(a)
    s = iv[sq(a[0]) ^ M(a[0],a[1]) ^ M(C,sq(a[1]))]
    return M(np.array([a[0]^a[1],a[1]]),s)

def kroot(a):
    t = R[a[1]]
    return np.array([R[a[0]]^M(R[C],t),t])

def ksq(a):
    t = sq(a[1])
    return np.array([sq(a[0])^M(C,t),t])

def view(h,i):
    # Coefficient order h0,h1 <-> h(theta+T[i]). Involutive.
    return np.array([h[0]^M(T[i],h[1]),h[1]])

def shift(x,delta):
    return np.array([x[0]^M(delta,x[1]),x[1]])

def public_geometry():
    # L_i=Q/(X+alpha_i), Q=prod q_i, U=Q^2.
    q = np.array([1],W)
    for k in K:
        q = np.pad(M(k,q),(0,2)) ^ np.pad(q,(1,1)) ^ np.pad(q,(2,0))
    u = np.zeros(69,W)
    u[::2] = sq(q)
    mat = z(35,35)
    for i, t in enumerate(T):
        alpha = np.array([t,1],W)
        v = np.array([1,0],W)
        for k in reversed(range(34)):
            mat[2*i:2*i+2,k] = ksq(v)
            v = kprod(v,alpha)
            v[0] ^= q[k]
        assert not v.any()
    mat[-1] = sq(q)
    w = np.hstack((mat, np.eye(35,dtype=W)))
    for k in range(35):
        j0 = k+int(np.flatnonzero(w[k:,k])[0])
        w[[k,j0]]=w[[j0,k]]
        w[k] = M(w[k],iv[w[k,k]])
        a = w[:,k].copy()
        a[k]=0
        w ^= M(a[:,None],w[k])
    eq(w[:,:35],np.eye(35,dtype=W))
    return q, u, mat, w[:,35:]

Q,U,LINE,INVERSE = public_geometry()

def linear(mat,x):
    # All coefficients are public. Keep each temporary under six MiB.
    out = z(len(mat),x.shape[1])
    for i in range(0,len(mat),4):
        out[i:i+4] = np.bitwise_xor.reduce(M(mat[i:i+4,:,None],x[None]),axis=1)
    return out

def jets(s):
    f = linear(LINE,s[::2])
    g = linear(LINE,s[1::2])
    a = f[:-1].reshape(17,2,-1)
    b = g[:-1].reshape(17,2,-1)
    return [(y^kprod(np.array([t,1],W),p),kroot(p))
            for p,y,t in zip(a,b,T)], (f[-1].copy(),R[g[-1]])

def unjets(a,last):
    w = len(last[0])
    f,g = z(35,w),z(35,w)
    for i,(y,e) in enumerate(a):
        p = ksq(e)
        f[2*i:2*i+2] = p
        g[2*i:2*i+2] = y ^ kprod(np.array([T[i],1],W),p)
    f[-1],g[-1] = last[0],sq(last[1])
    s = z(70,w)
    s[::2]=linear(INVERSE,f)
    s[1::2]=linear(INVERSE,g)
    return s

def walk(h,i,n,d,e,back=False):
    # Fixed schedule. Missing digits are zero. With a zero pair n,d,e
    # scale by 1/k. A zero B after a single partial step is legal too.
    # A,B in coefficient coordinates of the old nodes.
    for b in (range(i-1,-1,-1) if back else range(i)):
        k = K[b]^K[i]
        p,q = h[2*b:2*b+2]
        a = R[p[1]]
        t = shift(kroot(view(q,i)),R[k])
        if back:
            e = M(k,e) ^ kprod(t,d)
            n,d = d,M(k,n)^kprod(view(q,i),d)
            e ^= M(a,d)
            n,d = d,M(k,n)^kprod(view(p,i),d)
        else:
            e ^= M(a,n)
            n,d = M(iv[k],d^kprod(view(p,i),n)),n
            e = M(iv[k],e^kprod(t,n))
            n,d = M(iv[k],d^kprod(view(q,i),n)),n
    return n,d,e

def infwalk(h,n,d,e,back=False):
    # At t=1/X=0, q*=1+t+k*t^2, h*=h1+t*h0.
    for j0 in (range(33,-1,-1) if back else range(34)):
        h0,h1 = h[j0]
        u = R[h0^(h1 if j0%2 else 0)]
        if back:
            e ^= M(u,d)
            n,d = d,n^M(h1,d)
        else:
            e ^= M(u,n)
            n,d = d^M(h1,n),n
    return n,d,e

def one(w):
    return np.array([np.ones(w,W),np.zeros(w,W)])

def extract(s):
    w = s.shape[1]
    h = np.zeros((34,2,w),W)
    c = one(w)
    data,last = jets(s)
    first_stop = np.full(w,34,W)
    bad = np.zeros(w,bool)
    for i,(y,g) in enumerate(data):
        n,d,e = walk(h,i,kprod(c,y),c,kprod(c,g))
        dead = (n[0]|n[1])==0
        bad |= dead & e.any(axis=0)
        e[:,dead] = 0
        n[:,dead] = d[:,dead]
        d[:,dead] = 0
        a = view(kprod(d,kinv(n)),i)
        v = e ^ M(R[a[1]],n)
        dry = (v[0]|v[1])==0
        c = kinv(np.where(dry,n,v))
        b = view(ksq(kprod(c,n)),i)
        b[:,dry] = 0
        earlier = first_stop < 2*i
        bad |= earlier & ((~dry)|a.any(axis=0)|(dead!=((first_stop&1)==0)))
        new = dry & ~earlier
        bad |= new & ~dead & ~a.any(axis=0)
        first_stop[new] = 2*i+(~dead[new]).astype(W)
        h[2*i],h[2*i+1] = a,b
    # Scale the real boundary with one coordinate. Keep its complement and
    # one selector, which are recovered and cleared by the inverse walk.
    tag = c[0]==0
    lam = np.where(tag,c[1],c[0])
    assert np.all(lam)
    n,d,e = infwalk(h,M(lam,last[0]),lam,M(lam,last[1]))
    # A true exhausted fraction has odd or even parity at infinity.
    late = first_stop==34
    bad |= (~late) & ((e!=0)|((n==0)!=((first_stop&1)==0)))
    bad |= (~late) & ((d==0)!=((first_stop&1)!=0))
    bad |= late & (((n==0)&(e!=0)) | ((d==0)&(e==0)))
    return h,(n,d,e),(c[1].copy(),tag.copy()),bad

def top(h,t):
    n,d,e = t
    empty = n==0
    assert not e[empty].any() and np.all(d[empty])
    odd = (d==0) & (e==0)
    assert not np.any(empty&odd)
    last = ~(empty|odd)
    # First nonzero from the right is the last live coefficient.
    m = np.max(np.where(h.any(axis=1),np.arange(1,35)[:,None],0),axis=0)
    m[last]=35
    eq((m%2==1)&(m<35),odd)
    a = z(1,len(n))
    a[0,last]=n[last]
    b = z(2,len(n))
    b[1] = np.where(odd,n,d)
    b[0,last] = M(sq(e[last]),iv[n[last]])
    return a,b,m

def grow(h,t):
    a,b,m = top(h,t)
    for k in range(33,-1,-1):
        p,q = h[k]
        # At inactive steps b is a monomial and a=0. Keep q_i fixed.
        # Only the linear head is changed to X.
        idle = m<=k
        q = q ^ idle
        y = z(len(b)+1,len(m))
        y[:len(a)] ^= M(SLOTS[k],a)
        y[1:1+len(a)] ^= a
        y[2:] ^= a
        y[:-1] ^= M(p,b)
        y[1:] ^= M(q,b)
        r = b.copy()
        r[:,idle]=0
        a,b = r,y
    assert b[-1].all()
    return b,a

def modq(b,k):
    # Polynomial remainder in basis X, followed by public change to theta.
    x = b.copy()
    for r in range(len(x)-1,1,-1):
        x[r-1] ^= x[r]
        x[r-2] ^= M(SLOTS[k],x[r])
    return view(x[:2],k//2)

def peel(d,n):
    m = 35-j.first(d)
    w = len(m)
    h = np.zeros((34,2,w),W)
    for k in range(34):
        idle = m<=k
        assert not n[:,idle].any()
        v = modq(n,k)
        v[0] ^= idle
        u = modq(d,k)
        t = view(kprod(u,kinv(v)),k//2)
        t[:,idle] = 0
        h[k] = t
        # For inactive clocks, use old b=d/X, new a=0.
        b = n.copy()
        b[:,idle] = d[1:,idle]
        d = d.copy()
        d[:-1] ^= M(t[0],b)
        d[1:] ^= M(t[1]^idle,b)
        for r in range(len(d)-1,1,-1):
            d[r-1] ^= d[r]
            d[r-2] ^= M(SLOTS[k],d[r])
        assert not d[:2].any(), ('nondivisible',k)
        d,n = b,d[2:]
    live = m==35
    odd = (~live)&((m&1)!=0)
    a = np.where(odd,d[1],n[0])
    b = np.where(odd,0,d[1])
    e = R[M(n[0],d[0])]
    assert not d[0,~live].any() and not n[:,~live].any()
    return h,(a,b,e),m

def reverse(h,t,rho,m):
    x,lam,v = infwalk(h,*t,back=True)
    assert lam.all()
    last = M(x,iv[lam]),M(v,iv[lam])
    hi,bit = rho
    eq(np.where(bit,hi,lam),lam)
    c = np.array([np.where(bit,0,lam),hi])
    end = kinv(c)
    data = [None]*17
    for i in reversed(range(17)):
        p,q = h[2*i:2*i+2]
        dry = ~(q[0]|q[1]).astype(bool)
        dead = (m<=2*i)&((m&1)==0)
        n = kprod(kroot(view(q,i)),end)
        n[:,dry] = end[:,dry]
        d = kprod(view(p,i),n)
        e = M(R[p[1]],n) ^ np.where(dry,0,end)
        d[:,dead] = n[:,dead]
        n[:,dead] = 0
        n,d,e = walk(h,i,n,d,e,back=True)
        if i:
            end = kinv(d)
            n,e = kprod(n,end),kprod(e,end)
        else:
            eq(one(len(x)),d)
        data[i] = n,e
    return unjets(data,last)

def encode(s):
    h,t,rho,bad = extract(s)
    if bad.any():
        d,n = z(36,len(bad)), z(35,len(bad))
        if (~bad).any():
            d[:,~bad],n[:,~bad]=grow(h[:,:,~bad],tuple(v[~bad] for v in t))
        for a in np.flatnonzero(bad):
            d[:,a],n[:,a] = emergency(s[:,a])
        rho[0][bad],rho[1][bad] = 0,True
        return d,n,rho
    d,n = grow(h,t)
    return d,n,rho

def decode(d,n,rho):
    bad = rho[1] & (rho[0]==0)
    if bad.any():
        w = z(70,len(bad))
        for a in np.flatnonzero(bad):
            w[:,a] = emergency_inverse(d[:,a],n[:,a])
        if (~bad).any():
            w[:,~bad]=decode(d[:,~bad],n[:,~bad],tuple(v[~bad] for v in rho))
        return w
    h,t,m = peel(d,n)
    return reverse(h,t,rho,m)



def fixed_place():
    # Reuse the read-only R11 word solver only. No driver is invoked.
    path = LAB/'free_width_arch_11'/'max_place'/'check.py'
    spec = importlib.util.spec_from_file_location('dqi11_place',path)
    out = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(out)
    return out

pl = fixed_place()

def solve(d,n):
    x,w = R[d],R[n]
    a,b = x[::2],x[1::2]
    t = M(w[-1],iv[b[-1]])
    u,v = w[:34:2]^M(b[:17],t),w[1:34:2]
    aa,bb,y,_,_ = pl.solve(a,b,np.vstack((u,v)))
    l = z(35,len(t))
    l[:34:2],l[1:34:2],l[-1] = y[:17],y[17:],t
    nd = np.empty_like(d)
    nd[::2], nd[1::2] = sq(aa), sq(bb)
    return nd,j.dw.apply(nd,l)

def unsolve(d,y):
    # The inverse frames use no old L, numerator or support.
    a,b = R[d[::2]],R[d[1::2]]
    v = R[y[::-1]]
    x = j.ag.solve(v[:34],R[d[::-1]],34)
    t = v[-1]^j.plus1(M(a[1:],x[1::2]),0)
    aa,bb,r,_,_ = pl.solve(a,b,np.vstack((x[::2],x[1::2])),True)
    dd,n = np.empty_like(d),np.empty_like(y)
    dd[::2],dd[1::2] = sq(aa),sq(bb)
    n[:34:2] = sq(r[:17]^M(bb[:17],t))
    n[1::2] = sq(r[17:])
    n[-1] = sq(M(bb[17],t))
    return dd,n

def product_mod_35(f,x,q):
    # The factor f is fixed and public. Test only, outside the algorithm.
    a = z(len(f)+34,len(x[0]))
    for i in np.flatnonzero(f):
        a[i:i+35] ^= M(f[i],x)
    u = iv[q[-1]]
    for i in range(len(f)-2,-1,-1):
        a[i:i+35] ^= M(q[:35],M(a[35+i],u))
    return a[:35]

def checks(d,n,k,d0,p0,k0):
    # Independent scaled D, scaled numerator and values on the whole
    # nonzero support. No assumption of squarefreeness at the padding root.
    scale = M(d[-1],iv[d0[-1]])
    eq(d,M(scale,d0))
    eq(n,M(scale,product_mod_35(U,p0,d0)))
    diff = k ^ product_mod_35(U,k0,d0)
    for h,idx in j.groups(j.first(d0)):
        eq(j.rem(diff[:,idx],d0[h:,idx]),z(35-h,len(diff[0,idx])))
    return scale

def by_gap(d,p,stats):
    # Recover R09 jumps independently using the inverse of the *ordinary*
    # input CF rational fraction. Only run this after decode.
    a,b = d.copy(),np.vstack((p,z(1,d.shape[1])))
    pending = np.arange(d.shape[1])
    has = np.zeros(d.shape[1],bool)
    while len(pending):
        deg = j.degree(b)
        hi = j.degree(a)
        take = np.flatnonzero(deg>=0)
        if not len(take):break
        diff = hi[take]-deg[take]
        assert (diff>=1).all()
        has[pending[take[diff>1]]]=True
        for g,v in j.groups(diff):
            stats['jump_'+str(g)] += int(len(diff[v]))
        pending = pending[take]
        a,b = a[:,take],b[:,take]
        deg = deg[take]
        inv = iv[b[deg,np.arange(len(deg))]]
        for k in range(int(diff.max()),-1,-1):
            yy = np.flatnonzero(diff>=k)
            if k<=1:
                a[k:] ^= M(b[:36-k],M(inv,a[deg+k,np.arange(len(deg))]))
            else:
                a[k:,yy] ^= M(b[:36-k,yy],M(inv[yy],a[deg[yy]+k,yy]))
        a,b = b,a
    return has

def cohort(name,start,num,rows,p,mm):
    xs = mm[j.COHORTS[name]]
    assert len(xs)==num
    hh = {}
    stats, degrees = Counter(), Counter()
    gaps = Counter()
    for pos in range(0,num,3072):
        end = min(num,pos+3072)
        s = xs[pos:end,:70].T.astype(W)
        d,n,rho = encode(s)
        dd,y = solve(d,n)
        dr,nr = unsolve(dd,y)
        eq(d,dd);eq(d,dr);eq(n,nr)
        restored = decode(dr,nr,rho)
        eq(restored,s)
        # The reference maps are used solely for comparisons below.
        sl = slice(start+pos,start+end)
        orb = rows[sl,:36].T.astype(W)
        truep = p[sl].T.astype(W)
        truek = rows[sl,71:].T.astype(W)
        scale = checks(dd,nr,y,orb,truep,truek)
        gap = by_gap(orb,truep,gaps)
        stats['rows_with_jump'] += count(gap)
        degrees.update(map(int,35-j.first(d)))
        stats['nonidentity_scale'] += count(scale!=1)
        stats['emergency'] += count(rho[1] & (rho[0]==0))
        stats['low_carry_zero'] += count(rho[1] & (rho[0]!=0))
        stats['high_carry_zero'] += count(rho[0]==0)
        for tag,item in (('moments',s),('restored',restored),('D_N',np.vstack((d,n))),
                         ('D_N_after_solver',np.vstack((dr,nr))),('D_KU',np.vstack((dd,y))),
                         ('reference_D_K',np.vstack((orb,truek))),('reference_P',truep),
                         ('rho_and_selector',np.vstack(rho)),('jump_moments',s[:,gap])):
            hh.setdefault(tag,hashlib.sha256()).update(j.canonical_bytes(item))
        if pos==0 or end==num or end%30720==0:print('checked',name,end,flush=True)
    hh = {k:v.hexdigest() for k,v in hh.items()}
    old = j.read(LAB/'free_width_arch_09'/'receipts'/'double35.json')['VERIFIED']['cohorts'][name]
    term = j.read(LAB/'free_width_arch_09'/'receipts'/'dual35.json')['VERIFIED']['cohorts'][name]
    assert hh['moments']==hh['restored']==old['hashes']['moments']
    assert hh['reference_D_K']==term['hashes']['all_D_K']
    assert hh['reference_P']==term['hashes']['all_P']
    assert hh['D_N']==hh['D_N_after_solver']
    assert dict(gaps)==old['stats'], (gaps,old['stats'])
    print('VERIFIED',name,num,dict(stats),flush=True)
    return dict(rows=num,counts=dict(stats),support=dict(sorted(degrees.items())),
                reference_input_CF_jumps=dict(sorted(gaps.items())),hashes=hh,failed=0)

def full():
    rows,p = j.dw.data()
    mm = j.data6()
    assert not (rows.flags.writeable or p.flags.writeable or mm.flags.writeable)
    return {key:cohort(key,a,n,rows,p,mm) for key,a,n in
            [('historical',0,14),('directed',14,664),('weighted',678,102400)]}




# A distinct word-only escape branch. The marker (tag=1, hi=0) cannot
# occur under the regular gauge. High working storage is deliberately
# exposed; the price of this branch cannot be inferred from its frequency.
def trim(a):
    rows = np.flatnonzero(a)
    return a[:int(rows[-1])+1] if len(rows) else a[:0]

def pmul(a,b):
    if not len(a) or not len(b):return np.zeros(0,W)
    v = np.zeros(len(a)+len(b)-1,W)
    for i,x in enumerate(a):
        if x:v[i:i+len(b)] ^= M(x,b)
    return trim(v)

def add(a,b):
    v = np.zeros(max(len(a),len(b)),W)
    v[:len(a)] ^= a
    v[:len(b)] ^= b
    return trim(v)

def divide(a,b):
    assert b[-1]
    y = a.copy()
    d = len(a)-len(b)
    q = np.zeros(max(0,d+1),W)
    for k in range(d,-1,-1):
        q[k] = M(y[k+len(b)-1],iv[b[-1]])
        y[k:k+len(b)] ^= M(b,q[k])
    return trim(q),trim(y)

def eea(a,b,limit):
    u,v = np.zeros(0,W),np.ones(1,W)
    while len(b)>limit:
        q,r = divide(a,b)
        a,b = b,r
        u,v = v,add(u,pmul(q,v))
    return b,v

def emergency(s):
    f = trim(s[::-1])
    mon = np.zeros(71,W)
    mon[-1] = 1
    _,b = eea(mon,f,35)
    d = M(b,iv[b[-1]])
    p = pmul(d,f)[70:]
    _,n = divide(pmul(p,U),d)
    h = 36-len(d)
    assert h>=0 and d[0]
    return np.pad(d,(h,0)),np.pad(n,(h,35-h-len(n)))

def emergency_inverse(d,n):
    h = int(np.flatnonzero(d)[0])
    d,n = d[h:],n[h:]
    if len(d)==1:return np.zeros(70,W)
    g,v = eea(d,U,1)
    assert len(g)==1
    _,p = divide(pmul(n,M(v,iv[g[0]])),d)
    f = np.pad(p,(0,len(d)-1-len(p)))[::-1]
    out = np.pad(f,(0,70-len(f)))
    for i in range(70):
        out[i] = M(out[i],iv[d[-1]])
        k = min(len(d),70-i)
        out[i+1:i+k] ^= M(d[-2::-1][:k-1],out[i])
    return out

def value(p,t):
    y = np.zeros_like(t)
    for x in p[::-1]:
        y = M(y,t)^x
    return y

def derivative(d):
    y = np.zeros(len(d)-1,W)
    y[::2] = d[1::2]
    return y

def stress():
    # Build legal weighted moments from distinct public nonzero points,
    # including three different obstructions at the first two slots.
    q0 = np.array([K[0],1,1],W)
    f = pmul(q0,q0)
    cases = []
    for m in (3,4,5,35):
        loc = np.arange(1,m+1,dtype=W)
        d = np.ones(1,W)
        for t in loc:d = pmul(d,np.array([t,1],W))
        if m==3:n=q0
        if m==4:n=add(d,f)
        if m==5:n=f
        if m==35:n=Q
        y = M(value(n,loc),iv[M(value(derivative(d),loc),value(U,loc))])
        assert y.all()
        a = y.copy()
        s = np.zeros(70,W)
        for i in range(70):
            s[i] = np.bitwise_xor.reduce(a)
            a = M(a,loc)
        cases.append((s,np.pad(d,(35-m,0)),np.pad(n,(35-m,m-len(n))),loc,y))
    s = np.column_stack([v[0] for v in cases]+[np.zeros(70,W)])
    d,n,rho = encode(s)
    eq(rho[1] & (rho[0]==0),np.array([True]*4+[False]))
    dd,k = solve(d,n)
    for i,(_,a,b,t,y) in enumerate(cases):
        eq(d[:,i],a)
        eq(n[:,i],b)
        eq(M(value(k[:,i],t),iv[value(U,t)]),y)
    dr,nr = unsolve(dd,k)
    eq(dr,d);eq(nr,n)
    eq(s,decode(dr,nr,rho))
    return dict(descriptions=['N=q0','degree 4, N=D+q0^2','N=q0^2',
                              'N=product of all seventeen q_i','empty support'],
                support=[3,4,5,35,0],emergency_rows=4,nonzero_roots=47,
                s_sha256=hashlib.sha256(j.canonical_bytes(s)).hexdigest(),failed=0)

def scan_factors():
    x = np.arange(1,4096,dtype=W)
    u = value(U,x)
    eq(u,sq(value(Q,x)))
    assert np.all(u)
    # Pull the multiplier through the 12 binary coordinates of the
    # value at every public point. The locator does not change.
    basis = 1 << np.arange(12,dtype=W)
    t = M(iv[u][:,None],basis[None,:])
    eq(M(u[:,None],t),np.broadcast_to(basis,t.shape))
    return dict(points=len(x),basis_checks=int(t.size),failed=0,
                factors_sha256=hashlib.sha256(iv[u].astype('<u2').tobytes()).hexdigest())

def chart_certificate():
    # S_k(z)=sqrt(z)+sqrt(k)*sqrt(Tr z) has full rank over F after
    # untwisting the Frobenius. The other map is sqrt(Tr z) of rank 1.
    seed = np.eye(2,dtype=W)
    checks=0
    for i in range(17):
        for v in range(i):
            r = R[K[v]^K[i]]
            a = shift(kroot(seed),r)
            eq(a,np.array([[1,R[C]^r],[0,1]],W))
            eq(shift(kroot(M(2,seed)),r),M(R[2],a))
            assert R[2]!=2
            checks += 1
    assert checks==136
    return dict(ordered_old_pairs=checks,semilinear_ranks=[1,2],failed=0)

def interpolate(a,b):
    # Rank len(a)+len(b)-1, direct witness for the costed version.
    n = len(a)+len(b)-1
    V = np.ones((n,n),W)
    for i in range(1,n):V[i]=M(V[i-1],np.arange(n,dtype=W))
    f = M(linear(V.T,a if len(a)==n else np.vstack((a,z(n-len(a),a.shape[1])))),
          linear(V.T,b if len(b)==n else np.vstack((b,z(n-len(b),b.shape[1])))))
    return linear(pl.mat_inv(V.T.copy()),f)

def witness(raw):
    # Compare ordinary n carry to the reverse-ready carry on the same
    # actual full-degree inputs, including both endpoint maps.
    h,t,rho,bad = extract(raw)
    assert not bad.any()
    d,n= grow(h,t)
    w=raw.shape[1]
    assert d[0].all()
    ys,last = jets(raw)
    hh = np.zeros_like(h)
    c = one(w)
    for i,(y,g) in enumerate(ys):
        n1,d1,e1 = walk(hh,i,kprod(c,y),c,kprod(c,g))
        a = view(kprod(d1,kinv(n1)),i)
        v = e1^M(R[a[1]],n1)
        b = view(ksq(kprod(n1,kinv(v))),i)
        hh[2*i],hh[2*i+1],c=a,b,n1
    eq(hh,h)
    lam = np.where(c[0]!=0,c[0],c[1])
    endpoint = infwalk(hh,M(lam,last[0]),lam,M(lam,last[1]))
    d2,n2 = grow(hh,endpoint)
    rel = M(d[-1],iv[d2[-1]])
    eq(d,M(rel,d2));eq(n,M(rel,n2))
    h2,t2,m = peel(d2,n2)
    a,lam,b = infwalk(h2,*t2,back=True)
    back = (M(iv[lam],a),M(iv[lam],b))
    c = np.array([np.where(c[0]==0,0,lam),c[1]])
    jj=[None]*17
    for i in reversed(range(17)):
        p,q=h2[2*i:2*i+2]
        n1,d1 = c,kprod(c,view(p,i))
        e1=kprod(kinv(kroot(view(q,i))),c)^M(R[p[1]],c)
        y,c,g = walk(h2,i,n1,d1,e1,True)
        if i:
            u=kinv(c)
            y,g = kprod(u,y),kprod(u,g)
        else:eq(c,one(w))
        jj[i]=(y,g)
    eq(unjets(jj,back),raw)
    # Check every growth and reduction length by actual interpolation.
    a,b,_=top(h,t)
    grow_count,back_count=0,0
    for i in reversed(range(34)):
        k=SLOTS[i]
        p,q=h[i]
        vv=interpolate(h[i],b)
        grow_count+=len(vv)
        eq(vv[:-1]^np.vstack((z(1,w),M(q,b[:-1]))),M(p,b))
        eq(vv[-1],M(q,b[-1]))
        dd=vv.copy()
        dd[:-2]^=M(k,a);dd[1:-1]^=a;dd[2:]^=a
        x=dd.copy()
        if len(b)==2:
            x[2]^=M(q,b[1])
            back_count+=1
        else:
            x[1:]^=interpolate(h[i],b[1:])
            back_count+=len(b)
        for t0 in range(len(x)-1,1,-1):
            x[t0-1] ^= x[t0]
            x[t0-2] ^= M(k,x[t0])
        eq(x[2:],a)
        a,b = b,dd
    eq(a,n);eq(b,d)
    assert (grow_count,back_count)==(663,628)
    return dict(first_weighted_row_zero_based=99582,rows=w,full_weight=35,
                ordinary_n_reverse_quadratic_reciprocals=17+16,
                reciprocal_carry_reverse_quadratic_reciprocals=1+16,
                difference_in_quadratic_reciprocals=16,
                equal_heads=True,both_seed_scales_checked=True,
                interpolation_growth_M=grow_count,interpolation_peel_tail_M=back_count,
                failed=0)

def pricing():
    # M, K: multiplication in the base / quadratic field. I, J: inverses.
    # Public maps and all controls excluded. No charge for products with 1.
    # Count the reconstructed first d=1 in the reverse direction.
    def terms(back,short):
        old = 17*16//2
        n = list(range(2,36))
        tail = 2*sum(n)
        if short:tail=(sum(n)-1 if back else sum(l+1 for l in n))
        ledger = dict(old_pairs=dict(M=2*old,K=3*old),
                      normalize=dict(K=32,J=(16 if back else 0)),
                      own_pairs=dict(M=34,K=(34 if back else 33),J=(1 if back else 34)),
                      real_boundary=dict(M=2+68+1,I=1),
                      polynomial_tail=dict(M=tail),
                      peel_residues=dict(K=(34 if back else 0),J=(34 if back else 0)))
        totals=Counter()
        for row in ledger.values():totals.update(row)
        eqv=dict(M=totals['M']+3*(totals['K']+totals['J']),I=totals['I']+totals['J'])
        return dict(stages=ledger,counts=dict(totals),base_equivalent=eqv)
    def both(short):
        a,b=terms(False,short),terms(True,short)
        tt=Counter(a['counts'])+Counter(b['counts'])
        eqv=Counter(a['base_equivalent'])+Counter(b['base_equivalent'])
        products=42*tt['M']+99*tt['K']
        return dict(forward=a,backward=b,both=dict(tt),base_equivalent=dict(eqv),
                    T_products_only=products,T_with_separate_reciprocals=products+228*tt['J']+102*tt['I'])
    # 3 K-products >= 297, 7 M-sized outputs >= 294. A chart using
    # fewer than seven outputs would need three unbroken K-products.
    floor=dict(old_pairs=136*min(3*99,7*42),interior_handoffs=15*10*42,
               infinity_pairs=17*3*42,polynomial_cells=sum(range(3,37))*42)
    minimum=2*sum(floor.values())
    goals=[132794,148726]
    assert minimum==152544 and minimum>max(goals)
    return dict(target_Q=889,target_both_T=goals,prices_T=dict(M=42,K=99,I=102,J=228),
                units='M and I in F. K and J in quadratic extension. J priced as 3 M plus I. Field counts alone do not price a circuit.',
                direct=both(False),short=both(True),conditional_lower_bound=dict(
                    assumptions='Generic, isolated cells. Base-linear data with control products inside a query. Arbitrary control-only preprocessing is free. No paid result shared across cells.',
                    by_stage_T_per_direction=floor,both_T=minimum,
                    overshoot_T_by_target=[minimum-x for x in goals]),
                interface_bits=71*12+13,spare_bits_at_target=889-71*12-13,
                global_peak=None,HMR=None,net_saving=None,new_score=None,build=False,
                missing=['coherent stop and exception handling, cost and space of emergency path',
                         'field gates, HMR signs, controls, clearing, width at every cut',
                         'reprice the terminal, public mask map and scan in one integration'])

def save(name,obj):
    (HERE/name).write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')

def main():
    calc=pricing()
    print('model',calc['short']['both'],calc['short']['T_products_only'],flush=True)
    ex=stress()
    maps=scan_factors()
    cert=chart_certificate()
    raw=j.data6()[j.COHORTS['weighted']][99582:99598,:70].T.astype(W)
    w=witness(raw)
    print('VERIFIED stress and scale control',ex,w,flush=True)
    cohorts=full()
    assert sum(row['rows'] for row in cohorts.values())==103078
    verified = dict(scope='Raw 70 moments through scaled D*, N*=U P* mod D*, fixed-place word solver, and full inverse. Fixed public Google DQI benchmark only.',
                    spdx='Apache-2.0',script_sha256=hashlib.sha256((HERE/'check.py').read_bytes()).hexdigest(),
                    field_polynomial='0x1053',quadratic_constants=K.tolist(),
                    U_ascending=U.tolist(),solver='free_width_arch_11/max_place/check.py:solve',
                    cohorts=cohorts,public_scan=maps,scale_control=w,
                    emergency_test=ex,old_pair_check=cert)
    save('receipt.json',dict(VERIFIED=verified,PROJECTED=calc))
    handoff=dict(track='max_source',source_call='source76 S1+S2, reciprocal between consecutive twin places, scale into infinity and synthesis',
                 scope=verified['scope'],verified=dict(rows=103078,weighted=102400,
                 weighted_jumps=cohorts['weighted']['reference_input_CF_jumps'],
                 weighted_sha256=cohorts['weighted']['hashes']['moments'],
                 emergency_rows_in_main=sum(c['counts']['emergency'] for c in cohorts.values()),
                 synthetic_emergency=4,reverse_J_reduction=16,failed=0),
                 projected=calc,missing=calc['missing'],build=False,net_saving=None)
    save('handoff.json',handoff)
    print('VERIFIED 103078, PROJECTED build=false',flush=True)

if __name__=='__main__':main()
