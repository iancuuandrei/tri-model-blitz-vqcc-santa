# SPDX-License-Identifier: Apache-2.0
r"""Fixed #76 DQI [4095,4025,71]. Moving evaluation frames on the S3 half-degree port.
Run from max_panel, via python -I -B ..\guard.py check.py and the prescribed CPU prefix.
Word algebra and conditional tariffs only. No compiler, circuit file or verifier.

Local sources (Apache-2.0): the pinned R30 neon_bridge recurrence and field, R06
moment archive, R09/R10 Bezout coordinates, R32 chair front/schedule conventions,
R32 receipt digests and prices. See REPORT.md for the new frame and attribution.
"""
from pathlib import Path
import hashlib
import importlib.util
import json
from collections import Counter
from functools import cache
import numpy as np

HERE = Path(__file__).resolve().parent
LAB = HERE.parents[1]
P30 = LAB / "free_width_arch_30/neon_bridge/check.py"
PIN = "1da17fea3f883c931b350dc7baa51e824d7962c390c0bcd677d5c1576d23f05d"
assert hashlib.sha256(P30.read_bytes()).hexdigest() == PIN
spec = importlib.util.spec_from_file_location("r30_panel_field", P30)
F = importlib.util.module_from_spec(spec)
spec.loader.exec_module(F)
M, iv, sq, rt = F.mul, F.INV, F.SQ, F.SQRT
Z = np.int32
R32 = LAB / "s3_scalar_01/receipts"
def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))
def canonical(a):
    return np.ascontiguousarray(a, dtype="<u2").tobytes()
def eq(a,b):
    if not np.array_equal(a,b):
        raise AssertionError((a.shape,b.shape,np.argwhere(a!=b)[:5].tolist()))
def zero(*shape):
    return np.zeros(shape,dtype=Z)
def dot(a,b):
    return np.bitwise_xor.reduce(M(a,b),axis=0)
def product(a,b,n=None):
    if n is None:
        n=len(a)+len(b)-1
    if len(a)>len(b):
        a,b=b,a
    z=zero(n,*np.broadcast_shapes(a.shape[1:],b.shape[1:]))
    for i in range(min(n,len(a))):
        l=min(n-i,len(b))
        z[i:i+l]^=M(a[i],b[:l])
    return z
def divide_head(a,c,n):
    """First n descending quotient coefficients, or a truncated power series."""
    assert c[0].all() and len(a)>=n
    q=a[:n].copy()
    inv=iv[c[0]]
    for i in range(n):
        q[i]=M(q[i],inv)
        l=min(n-i,len(c))
        if l>1:
            q[i+1:i+l]^=M(c[1:l],q[i])
    return q
def remainder(a,c):
    assert c[-1].all()
    r=a.copy()
    inv=iv[c[-1]]
    for j in range(len(r)-len(c),-1,-1):
        r[j:j+len(c)]^=M(c,M(inv,r[j+len(c)-1]))
    assert not r[len(c)-1:].any()
    return r[:len(c)-1]
def chart(D,N=None):
    a=rt[D[::2]]
    b=rt[D[1::2]]
    assert b[-1].all()
    c=a[:-1]^M(M(a[-1],iv[b[-1]]),b[:-1])
    if N is None:
        return a,b,c
    u=rt[N[::2]]
    t=M(u[-1],iv[b[-1]])
    return a,b,c,t,np.stack((u[:-1]^M(b[:-1],t),rt[N[1::2]]),axis=1)
def weave(a,b,y,t=None):
    # R32 interleaving, with the cancelled public scan weight.
    c=zero(34,a.shape[-1])
    c[0::2]=b[1:][::-1]
    c[1::2]=a[1:][::-1]
    if t is not None:
        w=y[:,::-1].reshape(c.shape)
        final=t^dot(a[1:],y[:,0])
        return sq[np.vstack((final,product(c,w,34)[::-1]))]
    w=divide_head(rt[y[1:][::-1]],c,34)
    u=w.reshape(17,2,-1)[:,::-1].copy()
    return u,rt[y[0]]^dot(a[1:],u[:,0])
def partitions(a,c):
    """Read the pivot order only from the actual current denominator."""
    def walk(a,c,ids,drops):
        n=len(c)
        while n:
            assert len(a)==n+1 and a[-1].all() and c.any(0).all(), "non-scalar gcd"
            gs=np.argmax(c[::-1]!=0,axis=0)+1
            g=int(gs[0])
            if not (gs==g).all():
                for step in np.unique(gs):
                    loc=np.flatnonzero(gs==step)
                    yield from walk(a[:,loc],c[:,loc],ids[loc],drops)
                return
            drops=drops+(g,)
            n-=g
            b=c[:n+1]
            a,c=b,remainder(a,b)
        assert a[-1].all() and sum(drops)==17
        yield drops,ids
    yield from walk(a,c,np.arange(a.shape[1]),())
@cache
def grid(m,n):
    # m fixed distinct nodes, reconstructed by public linear maps.
    x=np.arange(m,dtype=Z)
    v=zero(m,n+1)
    v[:,0]=1
    for i in range(1,n+1):
        v[:,i]=M(v[:,i-1],x)
    u=np.hstack((v[:,:m],np.eye(m,dtype=Z)))
    for i in range(m):
        j=i+int(np.flatnonzero(u[i:,i])[0])
        u[[i,j]]=u[[j,i]]
        u[i]=M(u[i],iv[u[i,i]])
        b=u[:,i].copy()
        b[i]=0
        u^=M(b[:,None],u[i])
    eq(u[:,:m],np.eye(m,dtype=Z))
    return v,u[:,m:]
def lin(h,x):
    z=zero(len(h),*x.shape[1:])
    for i,row in enumerate(h):
        z[i]=dot(row.reshape((-1,)+(1,)*(x.ndim-1)),x)
    return z
def samples(p,m):
    if not m:
        return zero(0,*p.shape[1:])
    l=zero(m,*p.shape[1:])
    x=np.arange(m,dtype=Z).reshape((m,)+(1,)*(p.ndim-1))
    for j in range(len(p)-1,-1,-1):
        l=M(l,x)^p[j]
    return l
def interpolate(values,head):
    """Original coefficients from m samples and the actual unscaled high part."""
    m=len(values)
    if not m:
        return head
    v,vi=grid(m,m+len(head))
    low=lin(vi,values^lin(v[:,m:m+len(head)],head)) if len(head) else lin(vi,values)
    return np.concatenate((low,head))
def mv(h,b,trans=False):
    return np.stack([dot(row[:,None],b) for row in (h.swapaxes(0,1) if trans else h)])
def triangular_solve(h,b,lower):
    y=b.copy()
    n=len(h)
    for i in (range(n) if lower else reversed(range(n))):
        assert h[i,i].all()
        y[i]=M(y[i],iv[h[i,i]])
        a=slice(i+1,n) if lower else slice(0,i)
        y[a]^=M(h[a,i,None],y[i])
    return y
def strip(a,c,j,steps):
    """High shadow. Only the leading cone needed by the k pivot degrees is used.
    h has the shifted remainders as columns in the top k coefficient positions.
    The adjoint and the inverse use this as an algebra oracle, not as free storage.
    """
    k=sum(steps)
    n=len(c)
    m=n-k
    h=zero(k,k,a.shape[-1])
    f=None if j is None else j[m:][::-1].copy()
    a=a[::-1][:2*k]
    c=c[::-1][:2*k]
    tape=[]
    r=k
    for g in steps:
        assert not c[:g-1].any() and c[g-1].all() and a[0].all()
        b=c[g-1:]
        l=min(len(b),r)
        for t in range(g):
            idx=r-g+t
            count=min(l,idx+1)
            h[idx+1-count:idx+1,idx]=b[:count][::-1]
        q=divide_head(a,b,g+1)
        if f is not None:
            v=divide_head(f,b[:,None],g)
            f[:r]^=product(b[:,None],v,r)
            assert not f[:g].any()
            f=f[g:]
        else:
            v=None
        r-=g
        n-=g
        l=g+1+min(2*r,n)
        p=a[:l]^product(b,q,l)
        assert not p[:g+1].any()
        tape.append((g,q[::-1],None if v is None else v[::-1]))
        a,c=b,p[g+1:]
    assert n==m and r==0
    return a[0],h,tape
def flat(tape):
    return np.concatenate([f for _,_,f in reversed(tape)])
def center(tape,f,back=False):
    """Jq has entries q[i+j+1]. All jumps, no assumed maximum below 17."""
    z=np.empty_like(f)
    i=len(f)
    for g,q,_ in tape:
        i-=g
        if back:
            z[i:i+g]=product(q[:0:-1,None],f[i:i+g],g)[::-1]
        else:
            z[i:i+g]=divide_head(f[i:i+g][::-1],q[:0:-1,None],g)
    return z
def restore_top(a,c,tape):
    """Highest k+1 and k words of the two restored denominators."""
    k=sum(g for g,_,_ in tape)
    u=a[::-1][:k+1]
    v=c[::-1][:k+1]
    n=len(c)
    for g,q,_ in reversed(tape):
        n+=g
        l=min(k+1,n+1)
        w=product(q[::-1],u,l)
        count=min(len(v),l-g-1)
        if count>0:
            w[g+1:g+1+count]^=v[:count]
        v=zero(min(k+1,n),a.shape[-1])
        count=min(len(v)-g+1,len(u))
        v[g-1:g-1+count]=u[:count]
        u=w
    return u[::-1],v[:k][::-1]

def remap(toggle,x,y):
    mask=toggle if x.ndim==toggle.ndim else toggle[:,None]
    return np.where(mask,y,x),np.where(mask,x,y)
def transfer(items):
    """Polynomial matrix over the m simultaneous public evaluations."""
    c=np.zeros_like(items[0][1])
    a=c^1
    b=c.copy()
    d=a.copy()
    l=zero(len(c),2,c.shape[-1])
    e=l.copy()
    sources=[]
    for _,q,f in items:
        sources.append((c,d))
        if f is not None:
            l^=M(f,c[:,None])
            e^=M(f,d[:,None])
        a,b,c,d=c,d,a^M(q,c),b^M(q,d)
    eq(M(a,d)^M(b,c),np.ones_like(a))
    return (a,b,c,d,l,e),sources
def values(tape,m):
    return [(g,samples(q,m),None if f is None else samples(f,m)) for g,q,f in tape]
def closure(h):
    a,b,c,d,l,e=h
    swap=c==0
    a,c=remap(swap,a,c)
    b,d=remap(swap,b,d)
    assert c.all()
    return M(d^1,iv[c]),c,M(a^1,iv[c]),l,e,swap
def seven(ctrl,x,y,w,rev=False):
    """Exact endpoint closure, with an explicit row exchange on a zero pivot."""
    u,c,v,l,e,swap=ctrl
    if rev:
        x,y=remap(swap,x,y)
        u,v=v,u
    else:
        w=w^M(l,x[:,None])^M(e,y[:,None])
    x=x^M(u,y)
    y=y^M(c,x)
    x=x^M(v,y)
    if rev:
        w=w^M(l,x[:,None])^M(e,y[:,None])
    else:
        x,y=remap(swap,x,y)
    return x,y,w
def moving(items,x,y,w,stats=None):
    """Two successive Euclidean divisions per internal frame, final singleton allowed.
    True state, up to a row permutation, is (X/t+sY,tY,W+rY).
    The only low-data updates inside a frame are X,Y := Y,X+uY and W += pY.
    All variable control preparation and the final decoding are explicit.
    """
    t=np.ones_like(y)
    s=np.zeros_like(y)
    r=np.zeros_like(w)
    swap=np.zeros_like(y,dtype=bool)
    frames=[]
    for i in range(0,len(items),2):
        chunk=items[i:i+2]
        (a,b,c,d,l,e),src=transfer(chunk)
        oldswap=swap
        a,b=remap(oldswap,a,b)
        c,d=remap(oldswap,c,d)
        l,e=remap(oldswap,l,e)
        swap=c==0
        a,c=remap(swap,a,c)
        b,d=remap(swap,b,d)
        assert c.all()
        it=iv[t]
        z=M(d,iv[c])
        u=M(t,s)^M(sq[t],z)
        p=r^M(t[:,None],e^M(l,z[:,None]))
        xp,yp,wp=y,x^M(u,y),w^M(p,y[:,None])
        frames.append((oldswap,t,z,u,p,src,chunk,y,yp))
        t,s,r=M(c,it),M(a,it),M(l,it[:,None])
        x,y,w=xp,yp,wp
        assert t.all()
        if stats is not None:
            stats["moving_point_frames"]+=int(c.size)
            stats["moving_pivot_exchanges"]+=int(swap.sum())
    # No hidden free change of basis at the boundary.
    u,v=remap(swap,M(x,iv[t])^M(s,y),M(t,y))
    z=w^M(r,y[:,None])
    if stats is not None:
        stats["dropped_exit_row_terms_nonzero"]+=int((w!=z).sum())
    return (u,v,z),(frames,t,s,r,swap)
def inverse_moving(book,a,c,j):
    frames,t,s,r,swap=book
    a,c=remap(swap,a,c)
    y=M(c,iv[t])
    x=M(t,a^M(s,y))
    w=j^M(r,y[:,None])
    for _,_,_,u,p,_,_,_,_ in reversed(frames):
        x,y,w=y^M(u,x),x,w^M(p,x[:,None])
    return x,y,w
def adjoint(book,lam,h):
    """Adjoint with respect to the unscaled digits. lam=V_m^{-T} y_low.
    This does not read the digits or the incoming two user rows.
    """
    frames=book[0]
    z=zero(len(h),2,lam.shape[-1])
    rem=len(z)
    for old,t,q,_,_,src,chunk,y,yp in frames:
        bar=M(lam,y[:,None])
        bx=M(iv[t][:,None],M(lam,yp[:,None]))^M(M(t,q)[:,None],bar)
        by=M(t[:,None],bar)
        bx,by=remap(old,bx,by)
        for (c,d),(g,_,_) in zip(src,chunk):
            adj=M(c[:,None],bx)^M(d[:,None],by)
            v=grid(len(lam),max(g,len(lam)))[0]
            z[rem-g:rem]=lin(v[:,:g].T,adj)
            rem-=g
    assert rem==0
    return z
def pricing_strip(n,k):
    # Number of low coefficient products, excluding the two heads and
    # their scalar normalization. The return clips from the other end.
    def tariff(l,total):
        return 0 if not l else l+int(total>1)
    f=sum(tariff(min(n-i,2*(k-i)),n-i) for i in range(1,k+1))
    b=sum(tariff(min(n-i,k-1),n-i) for i in range(1,k+1))
    return f,b,k*(k-1)
def rate(n,k):
    f,b,j=pricing_strip(n,k)
    m=n-k
    if k==1:
        return 4*42*3*m
    low=(2*m+7*(m//2)+4*(m%2)) if k==2 else 7*m
    return 42*(2*(f+b)+4*(j+low))
@cache
def basic(n):
    if n==1:
        return 0,(1,)
    return min((rate(n,k)+basic(n-k)[0],(k,)+basic(n-k)[1])
               for k in range(1,n))
def choose(pattern):
    target=basic(sum(pattern))[1][0]
    j=1
    while j<len(pattern) and sum(pattern[:j+1])<=target:
        j+=1
    return pattern[:j],pattern[j:]
def panel(a,c,data,pattern,stats=None,back=False):
    """Chronological reduction followed by the transposed solve, or its inverse.
    No forward tapes or degree masks enter a reverse call.
    """
    if not pattern:
        assert len(c)==0 and len(data)==0 and a[-1].all()
        return data
    steps,after=choose(pattern)
    k,n=sum(steps),len(c)
    m=n-k
    lead,h,tape=strip(a,c,None if back else data,steps)
    x,y=samples(a,m),samples(c,m)
    w=zero(m,2,a.shape[-1]) if back else samples(data,m)
    items=values(tape,m)
    outcome,book=moving(items,x,y,w,stats)
    ctrl=closure(transfer(items)[0])
    if stats is not None:
        stats["panels"]+=a.shape[1]
        stats["closure_points"]+=int(m*a.shape[1])
        stats["closure_exchanges"]+=int(ctrl[-1].sum())
        if len(steps)>2:
            stats["multiple_frames_in_panel"]+=a.shape[1]
    direct=seven(ctrl,x,y,w)
    for u,v in zip(outcome,direct):
        eq(u,v)
    for u,v in zip((x,y,w),seven(ctrl,*direct,rev=True)):
        eq(u,v)
    ac,cc,jc=outcome
    A=interpolate(ac,lead[None])
    C=interpolate(cc,c[:0])
    if not back:
        f=flat(tape)
        eq(mv(h,f),data[m:])
        child=interpolate(jc,data[:0])
        small=panel(A,C,child,after,stats)
        z=center(tape,f)
        eq(center(tape,z,True),f)
    else:
        small=data[:m]
    V,vi=grid(m,n)
    lam=lin(vi.T,small)
    mixed=adjoint(book,lam,h)
    carry=lin(V[:,m:n].T,lam)
    if not back:
        high=triangular_solve(h.swapaxes(0,1),mixed^z,True)^carry
        out=np.concatenate((small,high))
        # Independent check of the full adjoint identity in the coefficient basis.
        eq(dot(out,data),dot(z,f)^dot(small,child))
        x0,y0,j0=inverse_moving(book,ac,cc,jc)
        eq(j0,w)
        if stats is not None:
            stats["high_interpolation_corrections_nonzero"]+=int(np.count_nonzero(carry))
    else:
        z=mv(h,data[m:]^carry,True)^mixed
        f=center(tape,z,True)
        child=panel(A,C,small,after,back=True)
        ff=[]
        pos=k
        for g,q,_ in tape:
            ff.append((g,q,f[pos-g:pos]))
            pos-=g
        # Controls are rebuilt from D, K via z. The forward book is unavailable.
        invitems=values(ff,m)
        _,fresh=moving(invitems,x,y,w)
        x0,y0,j0=inverse_moving(fresh,ac,cc,samples(child,m))
        out=interpolate(j0,mv(h,f))
        via=seven(closure(transfer(invitems)[0]),ac,cc,samples(child,m),rev=True)
        for u,v in zip((x0,y0,j0),via):
            eq(u,v)
    ah,ch=restore_top(A,C,tape)
    eq(interpolate(x0,ah),a)
    eq(interpolate(y0,ch),c)
    return out

def run_group(D,N,pattern,stats):
    a,b,c,t,j=chart(D,N)
    y=panel(b,c,j,pattern,stats)
    K=weave(a,b,y,t)
    Dp=np.zeros_like(N)
    Dp[::2]=D[1::2]
    eq(remainder(product(Dp,K),D),N)
    # Independent reconstruction. Only D,K supply the reverse map.
    a2,b2,c2=chart(D)
    y2,t2=weave(a2,b2,K)
    eq(y2,y)
    eq(t2,t)
    paths=list(partitions(b2,c2))
    assert len(paths)==1 and paths[0][0]==pattern
    j2=panel(b2,c2,y2,paths[0][0],back=True)
    eq(j,j2)
    nn=np.empty_like(N)
    nn[0::2]=sq[np.vstack((j2[:,0],np.zeros_like(t2)))^M(b2,t2)]
    nn[1::2]=sq[j2[:,1]]
    eq(nn,N)
    return K,y

def replay(limit=None):
    raw=np.load(LAB/"free_width_arch_06/tmp/tape.npy",mmap_mode="r",allow_pickle=False)
    assert raw.shape==(103078,141) and raw.dtype==np.uint16
    expected=read(R32/"front.json")["VERIFIED"]
    params=F.build_76_tables()
    assert list(map(int,params["order"]))==expected["order"]
    gains=iv[M(F.ELTS[1:],params["U_eval"][1:])]
    assert gains.all() and len(gains)==4095
    collect={}
    rankset=[]
    for name,start,end in (("historical",102400,102414),("directed",102414,103078),("weighted",0,limit or 102400)):
        stats,errs,steps,exceptions=Counter(),Counter(),Counter(),Counter()
        hh={s:hashlib.sha256() for s in ("raw","D","N","K","y")}
        n=0
        for offset in range(start,end,4096):
            row=raw[offset:min(offset+4096,end),:70]
            hh["raw"].update(canonical(row))
            er,D,N,_,_=F.run_76_batch(row.T.astype(Z))
            errs.update(e for e in er if e)
            ids=np.flatnonzero([not e for e in er])
            D,N=D[:,ids],N[:,ids]
            assert not F.verify_congruence_batch(row[ids].T.astype(Z),D,N,params["U"])
            K=np.empty_like(N)
            Y=zero(17,2,len(ids))
            n+=len(ids)
            _,b,c=chart(D)
            seen=zero(len(ids))
            for p,l in partitions(b,c):
                seen[l]+=1
                for degree in p:
                    steps[degree]+=len(l)
                exceptions[max(p)]+=len(l)
                K[:,l],Y[:,:,l]=run_group(D[:,l],N[:,l],p,stats)
                if name=="weighted" and offset<8192 and max(p)==1:
                    rankset.append((D[:,l],N[:,l],K[:,l]))
            assert (seen==1).all()
            for s,o in (("D",D.T),("N",N.T),("K",K.T),("y",Y.swapaxes(0,1).reshape(34,-1).T)):
                hh[s].update(canonical(o))
            if name=="weighted" and offset%20480==0:
                print("weighted rows",n,flush=True)
        digests={s:h.hexdigest() for s,h in hh.items()}
        ref=expected["groups"][name]
        if not limit or name!="weighted":
            assert ref["digests"]==digests
            assert ref["failures"]==dict(errs) and n==ref["passed_S1_S2"]
            assert all(steps[i]==ref["by_degree"][str(i)] for i in range(1,18))
        assert sum(i*w for i,w in steps.items())==17*n
        assert sum(errs.values())+n==end-start
        collect[name]=dict(rows=end-start,passed_S1_S2=n,upstream_failures=dict(errs),
            degree_step_counts=dict(sorted(steps.items())),largest_drop_per_row=dict(sorted(exceptions.items())),
            forward_point_statistics=dict(sorted(stats.items())),digests=digests,
            non_scalar_gcd=0,wrong_K_residue=0,wrong_D_or_N_restoration=0,
            failed_panel_adjoint_pairings=0,wrong_moving_or_closure=0)
        print(name,n,dict(sorted(exceptions.items())),dict(stats),flush=True)
    return collect,[np.concatenate(cols,axis=1) for cols in zip(*rankset)]

def regular(d,n):
    a,b,c,t,j=chart(d,n)
    qlist=[]
    states={}
    heads=[t,M(a[-1],iv[b[-1]])]
    for size in range(17,0,-1):
        assert c[-1].all()
        states[size]=(b,c,j)
        q=divide_head(b[::-1],c[::-1],2)[::-1]
        f=M(j[-1],iv[c[-1]])
        qlist.append((1,q,f[None]))
        heads.append(b[-1])
        j=j[:-1]^M(c[:-1,None],f)
        b,c=c,(b^product(q,c))[:size-1]
    heads.append(b[-1])
    return states,qlist,np.stack(heads)
def words(*v):
    return np.concatenate([a.reshape(-1,a.shape[-1]) for a in v])
def split_basis(base,n):
    # Chunked reduction by the same dense initial binary pivots for all 120 tests.
    look=[]
    while all(i in base for i in range(n-6,n)):
        n-=6
        table=[0]
        for j in range(6):
            w=base[n+j]
            w^=table[(w>>n)&((1<<j)-1)]
            table+=[v^w for v in table]
        look.append((n,table))
    return {i:x for i,x in base.items() if i<n},look
def rankadd(basis,data,look=()):
    # The columns of the binary matrix are input instances. Every bit
    # of each word is a row. Arbitrary free binary affine operations are allowed.
    for block in range(0,len(data),32):
        sub=data[block:block+32]
        bits=(sub[:,None,:]>>np.arange(12,dtype=Z)[None,:,None])&1
        packed=np.packbits(bits,axis=-1,bitorder="little")
        for r in packed.reshape((-1,packed.shape[-1])):
            h=int.from_bytes(r,"little")
            for shift,table in look:
                h^=table[(h>>shift)&63]
            while h:
                i=h.bit_length()-1
                if i not in basis:
                    basis[i]=h
                    break
                h^=basis[i]
    return len(basis)
def controls(q,n,k):
    return transfer(values(q[17-n:17-n+k],n-k))[0]
def verify_dimensions(src):
    # Data used only as witnesses. No membership information reaches S3.
    d,n,K=src
    states,q,heads=regular(d,n)
    keep=np.ones(d.shape[1],bool)
    for size in range(3,18):
        for k in range(2,size):
            h=controls(q,size,k)
            keep&=h[2].all(axis=0)
    ids=np.flatnonzero(keep)[:5120]
    assert len(ids)==5120
    d,n,K=[s[:,ids] for s in src]
    states,q,heads=regular(d,n)
    x,b,_=chart(d)
    y,t=weave(x,b,K)
    z=center(q,flat(q))
    free=words(d,n,K,heads,y,z,*(v for _,a,b in q for v in (a,b)))
    base={len(ids)-1:(1<<len(ids))-1}
    base_rank=rankadd(base,free)
    left,look=split_basis(base,len(ids))
    table={}
    digest=hashlib.sha256()
    for size in range(3,18):
        curr=left.copy()
        rankadd(curr,words(*states[size]),look)
        for k in range(2,size):
            m=size-k
            span=curr.copy()
            rankadd(span,words(*states[m]),look)
            fixed=len(span)
            h=controls(q,size,k)
            a,b,c,e,l,s=h
            assert c.all()
            u,sc,v,ll,ss,sw=closure(h)
            assert not sw.any()
            # A single virtual clock over k input steps. No reconstruction
            # charges here. Diagnose its three control words per point.
            z=M(e,iv[c])
            p=s^M(l,z[:,None])
            compressed=words(z,p)
            rr=rankadd(span.copy(),compressed,look)-fixed
            assert rr==36*m,(size,k,rr,m)
            for x in (compressed,u,sc,v,ll,ss):
                digest.update(canonical(x))
            rec=dict(m=m,affine_rank=fixed+base_rank-len(left),moving_entry_rank=rr)
            if k>=3:
                cur=span.copy()
                den=rankadd(cur,words(u,sc,v),look)-fixed
                allctrl=rankadd(cur,words(ll,ss),look)-fixed
                assert den==12*(2*m+min(k,m)),(size,k,den)
                assert allctrl-den==24*(min(m,k-1)+min(m,k)),(size,k,allctrl-den)
                rec.update(den_bits=den,both_rows_after_den_bits=allctrl-den,total_bits=allctrl)
            table[str(size)+"/"+str(k)]=rec
        if size%4==1:
            print("binary ranks through",size,flush=True)
    return dict(regular_available=src[0].shape[-1],regular_no_pole_available=int(keep.sum()),
        rows=len(ids),global_affine_rank=base_rank,window_count=len(table),
        closure_window_count=sum("total_bits" in v for v in table.values()),
        sources_sha256=hashlib.sha256(canonical(free)).hexdigest(),
        control_words_sha256=digest.hexdigest(),windows=table)

def projected(rank):
    prior=read(R32/"bounds.json")["VERIFIED"]["original_charges"]
    fixed=sum(prior[s] for s in ("inlet","scale","triangle"))
    other=sum(prior[s] for s in ("control","inverse","flag_transfer","center"))
    assert fixed==35592 and other==49796
    assert prior["den_products"]+prior["row_products"]==4*42*(151+272)
    def fee(n,k,mode):
        if k<3 or mode=="free_controls":
            return 0
        row=rank["windows"][f"{n}/{k}"]
        allbits=max(0,row["total_bits"]-24)
        denbits=max(0,row["den_bits"]-24)
        if mode=="two_primal_bit_rank":
            return 2*allbits
        if mode=="two_primal_word_rank":
            return 2*42*((allbits+11)//12)
        if mode=="four_den_two_rhs_word_rank":
            return 2*42*((allbits+11)//12+(denbits+11)//12)
        raise ValueError(mode)
    @cache
    def best(n,mode):
        if n==1:
            return 0,(1,)
        return min((rate(n,k)+fee(n,k,mode)+best(n-k,mode)[0],
                    (k,)+best(n-k,mode)[1]) for k in range(1,n))
    models={}
    for mode in ("free_controls","two_primal_bit_rank","two_primal_word_rank","four_den_two_rhs_word_rank"):
        price,path=best(17,mode)
        n=17
        record=[]
        for k in path:
            m=n-k
            f,b,j=pricing_strip(n,k)
            base=rate(n,k) if n>1 else 0
            extra=fee(n,k,mode)
            record.append(dict(n=n,k=k,m=m,head_tail_products_down=f,head_tail_products_up=b,
                 two_high_RHS_products=j,transfer_including_high_both_ways_T=base,controls_both_ways_T=extra))
            n=m
        assert n==0 and sum(t["transfer_including_high_both_ways_T"]+t["controls_both_ways_T"] for t in record)==price
        models[mode]=dict(cost_T=fixed+price,above_integer_82307_T=fixed+price-82307,
            above_development_86900_T=fixed+price-86900,
            if_four_old_categories_retained_T=fixed+price+other,panels=record)
    return dict(build=False,net_saving=None,full_Q=None,full_T=None,new_score=None,
        official_run=False,upload=False,
        scope="Regular scalar panels only. Separate fixed 42-T low data products. "
              "Densely reshaped endpoint with 7 products per point for k>=3; direct for k=1 and R32 seven-product RHS pairs for k=2. "
              "Transposed preparation, selection, erasure and all extra storage unpriced. "
              "Each priced panel has a fresh coefficient interface; two arbitrary free words allowed. "
              "Bit and word charges are alternatives. No lower bound outside the cost grammar.",
        fixed_old_inlet_scale_triangle_T=fixed,omitted_old_control_inverse_flags_center_T=other,
        baseline_76_charged_S3_T=88926.763743,target_strict_S3_T=82307.69,development_T=86900,
        models=models,
        storage_example=dict(boundary_words=71,external_bits=13,scratch_bits=24,
           all_gauge_words_per_point=4,swap_bits_per_point=1,ten_point_extra_bits=490,
           ten_point_materialized_Q=1355,one_point_seven_extra_words_Q_without_selector=949))

def gain_check():
    t=F.build_76_tables()
    x=F.ELTS[1:]
    extra=np.ones_like(x)
    for d in F.R30_S3_ORDER:
        extra=M(extra,sq[sq[x]^x^d])
    base=M(x,t["U_eval"][1:])
    g=iv[base]
    prior=iv[M(base,extra)]
    assert base.all() and extra.all()
    eq(M(prior,extra),g)
    for j in range(12):
        eq(M(g,1<<j),M(prior,M(extra,1<<j)))
    return dict(order=list(map(int,t["order"])),quadratic_places=list(map(int,F.R30_S3_ORDER)),
        points=len(x),linear_basis_values=12*len(x),public_nonzero=True,
        changed_points=int(np.count_nonzero(g^prior)),new_gain_sha=hashlib.sha256(canonical(g)).hexdigest())
def stress():
    # One-/multi-jump stress, including all widths of an individual gap.
    # No generated inputs enter the actual cohort scoring.
    rng=np.random.default_rng(763312)
    choices={(1,)*17,(2,)*8+(1,),(1,)+(2,)*8,(3,4,2,5,3),(8,9),(10,1,6)}
    for g in range(2,18):
        for p in {0,(17-g)//2,17-g}:
            choices.add((1,)*p+(g,)+(1,)*(17-g-p))
    stats=Counter()
    def rand(*shape):
        return rng.integers(0,4096,size=shape,dtype=Z)
    width=8
    for pattern in sorted(choices):
        b=rand(1,width)|1
        c=zero(0,width)
        for g in reversed(pattern):
            q=rand(1+g,width)
            q[-1]|=1
            q[:-1,0]=0
            old=product(q,b)
            old[:len(c)]^=c
            b,c=old,b
        A=M(rand(width),b)
        A[:len(c)]^=c
        D=zero(36,width)
        D[::2],D[1::2]=sq[A],sq[b]
        K=rand(35,width)
        K[:,1]=0
        dp=zero(35,width)
        dp[::2]=D[1::2]
        N=remainder(product(dp,K),D)
        _,B,C=chart(D)
        paths=list(partitions(B,C))
        assert len(paths)==1 and paths[0][0]==pattern
        out,_=run_group(D,N,pattern,stats)
        eq(out,K)
    return dict(patterns=len(choices),columns=len(choices)*width,largest_step=17,
        zero_low_quotient_columns=len(choices),zero_payload_columns=len(choices),
        moving_exchange_count=stats["moving_pivot_exchanges"],closed_exchange_count=stats["closure_exchanges"],
        wrong_K=0,wrong_restoration=0)
def save(name,value):
    (HERE/name).write_text(json.dumps(value,indent=2,ensure_ascii=True,allow_nan=False)+"\n",encoding="utf-8")
def main():
    syn=stress()
    print("synthetic",syn,flush=True)
    gain=gain_check()
    groups,src=replay()
    rank=verify_dimensions(src)
    bill=projected(rank)
    verified=dict(scope="Exact field algebra on fixed #76 word port and binary matrix ranks. No gate or HMR claim.",
        bridge_sha256=PIN,program_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        source_orientation="First 70 raw columns as received. Original #76 order.",
        public_scan=gain,groups=groups,synthetic=syn,
        regular_test_partition=list(basic(17)[1]),binary_control_rank=rank)
    early=rank["windows"]["17/7"]
    totals={k:r["cost_T"] for k,r in bill["models"].items()}
    note=dict(build=False,net_saving=None,official_run=False,upload=False,
        member="max_panel",status="WORD_VERIFIED_NO_GATE_CANDIDATE",
        evidence="receipt.json",summary="REPORT.md",
        verified=dict(word_rows=sum(q["passed_S1_S2"] for q in groups.values()),upstream_directed_rejected=74,
            moving_frames=groups["weighted"]["forward_point_statistics"]["moving_point_frames"],
            weighted_pivot_exchanges=groups["weighted"]["forward_point_statistics"]["moving_pivot_exchanges"],
            regular_witness_rows=rank["rows"],moving_rank_17_7=early["moving_entry_rank"],
            closed_rank_17_7=early["total_bits"],public_gain_basis=gain["linear_basis_values"]),
        projected_T=totals,
        limitation="Costs are conditional scalar models. No exact T/Q, no HMR simulation, no score or credited saving. "
                   "Surpassing the estimate requires crossing the explicit coefficient boundary or changing the multiplication model.")
    save("receipt.json",dict(VERIFIED=verified,PROJECTED=bill))
    save("handoff.json",note)
    assert read(HERE/"receipt.json")==json.loads(json.dumps(dict(VERIFIED=verified,PROJECTED=bill)))
    assert read(HERE/"handoff.json")==note
    print("verification",note,flush=True)
    for typ,rec in bill["models"].items():
        print(typ,rec["cost_T"],[i["k"] for i in rec["panels"]])
if __name__=="__main__":
    main()
