# SPDX-License-Identifier: Apache-2.0
"""Clean-room local experiment. Public fixed VQCC DQI decoding benchmark only.

Use the CPU prefix, then python -I -B ..\\guard.py check.py from max_translate.
R27/product supplies field/data/ports and R23 neon_local supplies the R01,
R03, R11, R12, R13, R16 primitives. No other experiment is launched.
"""
from pathlib import Path
from collections import Counter
from functools import cache
from hashlib import sha256
import sys, json, gc
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'chair'))
import product as m
import first as r27
from chart import sqrt_words
B, Z, mul, sq, zero, prod, invq, eq = m.B, m.Z, m.mul, m.sq, m.zero, m.prod, m.iv, m.eq
pt, ag = B.pt,B.ag
CUT = 8
def sha(x):
    return sha256(np.ascontiguousarray(x,dtype='<u2').tobytes()).hexdigest()

def square(a, n):
    out=zero(n,2,a.shape[-1])
    v=sq(a[:(n+1)//2])
    v[:,0]^=m.kap[v[:,1]]
    out[::2][:len(v)]=v
    out[1::2,0][:min(len(v),n//2)]=v[:n//2,1]
    return out

def accum(out,a,x,shift,lo):
    """XOR the additive polynomial a*q^shift*x^2, only at rows >= lo."""
    stop=len(out)-shift
    if stop<=0 or not len(a) or not len(x):return
    t=max(0,lo-shift)
    if len(a)==1:
        z=x[:(stop+1)//2]
        v,c=m.square_digit(z,a[0])
        for p,w in ((0,v),(1,c)):
            u=max(0,(t+1-p)//2)
            dst=out[shift+p+2*u:shift+p+2*len(w):2]
            dst^=w[u:u+len(dst)]
        return
    u=square(x,stop)
    out[shift+t:]^=prod(a,u,stop)[t:]

def solve_piece(x, f, a, r, k, back, w0):
    """Reuse the read-only driver prefixes in the numerical oracle.
    No inversion of the long polynomial F.
    """
    s=0 if back else r
    driver=prod(f,x[:k],k)
    if back:
        driver[:r]^=w0
        accum(driver,a,w0,0,0)
        assert not driver[:r].any()
    def at(j):
        y=driver[:j].copy()
        u=(j-s+1)//2
        if u>0 and (not back or u>r):
            assert u<j
            accum(y,a,at(u),s,0)
        return y
    w=at(k)
    if back:w[:r]^=w0
    return w

def stream(f,g,x,e,back=False,fn=None,d=None):
    """No in-place triangular multiplications. Read the strictly causal
    map in at most six descending bands. The batched checker memoizes the
    contracted vector, never a source of scratch-space or gate claims.
    """
    r=e+1;n=len(x);k=(n+1)//2
    assert k>=r
    if back:
        w0=invq(fn,r)
        assert not x[:r].any()
    else:
        w0=prod(f,x[:r],r)
        d=invq(prod(f,w0,r),r)
        fn,_=B.fg_step_q(f,g,d,e)
    w=solve_piece(x,f,fn if back else g,r,k,back,w0)
    eq(w[:r],w0)
    t=n
    while t>r:
        l=max((t+1)//2,r)
        accum(x[:t],d,w[:l],0,l)
        t=l
    accum(x[:r],d,w0,0,0)
    if not back:assert not x[:r].any()
    return fn,d

def split_step(f,g,x,e,back=False,fn=None,d=None):
    """Single shortened transform plus two projected middle products.

    For t=2b>=k change x[t:] using P=[F x]_{b:k} and
    R=[q^r G W^2]_{b:k} in the outward computation. Inward use
    Z=x+dW^2 and R=[Fn W^2]_{b:k} with the same P operator.
    All uses of x by P are BEFORE the respective low update.
    """
    r=e+1;n=len(x);k=(n+1)//2;b=max(r,(k+1)//2)
    assert r<=b<=k
    # On a jump, the degree-r denominator is needed for the pivot only.
    if back:
        assert not x[:r].any()
        w0=invq(fn,r)
    else:
        w0=prod(f,x[:r],r)
        d=invq(prod(f,w0,r),r)
        fn,_=B.fg_step_q(f,g,d,e)
    if k>b:
        px=prod(f,x[:k],k)[b:]
        accum(x,d,px,2*b,2*b)
    # Tiny kernel solves W = F x + A W^2 only up to q^b.
    if back:
        m.tri(x[r:b],f,False)
        x[:r]=w0
        m.shear(x[:b],fn,0,r,True)
    else:
        m.tri(x[:b],f,False)
        m.shear(x[:b],g,r,r,True)
    eq(x[:r],w0)
    if k>b:
        Q=zero(k,2,x.shape[-1])
        accum(Q,fn if back else g,x[:b],0 if back else r,b)
        accum(x,d,Q[b:],2*b,2*b)
    accum(x,d,x[:b],0,b)
    if not back:
        m.shear(x[:b],fn,0,r,False)
        m.tri(x[r:b],f,True)
        x[:r]=0
    else:
        m.shear(x[:b],g,r,r,False)
        m.tri(x[:b],f,True)
    return fn,d

def trajectory(H, test, collect):
    """R13/R16 controls, including arbitrary odd jumps and padding.
    Inverse control flow below sees only the terminal pair, without a tape.
    """
    n=H.shape[-1]
    F=zero(19,2,n);F[0,0]=1;G=zero(18,2,n)
    Y=H.copy();pos=zero(n);stats=Counter()
    for i in range(35):
        loc=np.flatnonzero(pos==i)
        if not len(loc):continue
        L=35-i
        for e,w in m.part(m.order(Y[:L,:,loc])):
            ids=loc[w];a=len(ids)
            f=F[:i//2+1,:,ids];g=G[:(i+1)//2,:,ids]
            assert f[0].any(0).all()
            F[:,:,ids]=0;G[:,:,ids]=0
            stats[f'{i}/{e}']+=a
            if e==L:
                j=L//2
                if L%2:
                    F[j+1:j+1+len(g),:,ids]=g;G[j:j+len(f),:,ids]=f
                else:
                    F[j:j+len(f),:,ids]=f;G[j:j+len(g),:,ids]=g
                pos[ids]=35;continue
            u=2*e+1
            assert u<=L
            v=Y[e:L,:,ids].copy()
            need=collect is not None and i==CUT and e==0
            if need:
                inport=np.vstack((B.q_unpack_words(f,i+1),B.q_unpack_words(g,i),v.reshape(-1,a)))
            fn,d=test(f,g,v,e)
            assert not v[:e+1].any() and not fn[(i+u)//2+1:].any()
            if need:
                outport=np.vstack((B.q_unpack_words(fn,i+2),B.q_unpack_words(f,i+1),v[1:].reshape(-1,a)))
                collect(inport,outport)
            F[:(i+u)//2+1,:,ids]=fn[:(i+u)//2+1];G[e:e+len(f),:,ids]=f
            Y[:,:,ids]=0;Y[:L-u,:,ids]=v[e+1:]
            pos[ids]+=u
    assert (pos==35).all() and not Y.any()
    return B.q_unpack_words(F[:18],36),B.q_unpack_words(G[:18],35),stats

def restore(a,b,test):
    n=a.shape[1];F=B.q_pack_words(a,18);G=B.q_pack_words(b,18)
    Y=zero(35,2,n);stats=Counter()
    u,v=m.order(F),m.order(G)
    pad=2*np.minimum(u,v)+(u>v).astype(Z)
    assert np.all(pad<=35)
    pos=35-pad
    for p,ids in m.part(pad):
        if not p:continue
        stats[f'{35-p}/{p}']+=len(ids);r=p//2
        if p%2:f=G[r:,:,ids];g=F[r+1:,:,ids]
        else:f=F[r:,:,ids];g=G[r:,:,ids]
        F[:,:,ids]=0;G[:,:,ids]=0
        F[:len(f),:,ids]=f;G[:len(g),:,ids]=g
    for i in range(35,0,-1):
        loc=np.flatnonzero(pos==i)
        if not len(loc):continue
        for e,w in m.part(m.order(G[:(i+1)//2,:,loc])):
            ids=loc[w];L=35-i;h=2*e+1;j=i-h
            assert j>=0
            stats[f'{j}/{e}']+=len(ids)
            fn=F[:i//2+1,:,ids];f=G[e:e+j//2+1,:,ids]
            d=prod(fn,invq(f,e+1),e+1)
            p=prod(d,f,max(len(fn),len(f)+e+1));p[:len(fn)]^=fn
            assert not p[:e+1].any() and not p[e+1+(j+1)//2:].any()
            g=p[e+1:e+1+(j+1)//2]
            buf=zero(L+e+1,2,len(ids));buf[e+1:]=Y[:L,:,ids]
            test(f,g,buf,e,True,fn,d)
            assert buf[0].any(0).all()
            Y[:,:,ids]=0;Y[e:L+h,:,ids]=buf
            F[:,:,ids]=0;G[:,:,ids]=0;F[:len(f),:,ids]=f;G[:len(g),:,ids]=g
            pos[ids]=j
    assert not pos.any() and not G.any()
    F[0,0]^=1;assert not F.any()
    return Y,stats


def dual(f,g,x,e,back=False,fn=None,d=None):
    """Both maps take exactly the same state, and their outputs coincide
    at EVERY cut. Each therefore composes to the verified word map
    in both directions. The inverse needs no saved control tape.
    """
    alt=x.copy()
    p,q=split_step(f,g,x,e,back,fn,d)
    u,v=stream(f,g,alt,e,back,fn,d)
    eq(p,u);eq(q,v);eq(x,alt)
    return p,q

def validate(quick=False):
    ref=json.loads((HERE.parent/'receipts'/'product.json').read_text('utf-8-sig'))['VERIFIED']
    _,lin,back=B.h_matrices()
    info={};rh=sha256();sig=sha256()
    src=np.empty(((1401 if quick else ref['rows']),71),np.uint16);dst=np.empty_like(src);p=0
    def collect(x,y):
        nonlocal p
        assert len(x)==len(y)==71
        u=x.shape[1];src[p:p+u]=x.T;dst[p:p+u]=y.T;p+=u
    for name,data in m.cohorts(False):
        if quick:data=data[:64] if name=='weighted' else data
        startp=p
        hashes={z:sha256() for z in ('original','FG','DP','restored')}
        events=Counter()
        for start in range(0,len(data),4096):
            raw=data[start:start+4096].T.astype(Z);n=raw.shape[-1]
            H=B.linear_mat(lin,raw[::-1]).reshape(35,2,n)
            F,G,stats=trajectory(H,dual,collect)
            events.update(stats)
            restored,sr=restore(F,G,dual)
            eq(restored,H);assert stats==sr
            rr=B.linear_mat(back,restored.reshape(70,n))[::-1]
            eq(rr,raw)
            d,g,_=m.P.ref.unpack_pair(F,G)
            out=m.P.transform(d,g)
            eq(m.P.restore_moments(d,out),raw[::-1])
            af,bf=m.P.repack(d,m.P.transform(d,out));eq(af,F);eq(bf,G)
            for key,v in zip(hashes,(raw,np.vstack((F,G)),np.vstack((d,out)),rr)):
                hashes[key].update(m.j.canonical_bytes(v))
            rh.update(m.j.canonical_bytes(raw));sig.update(m.j.canonical_bytes(np.vstack((d,out))))
            print('VALUES',name,n+start,flush=True)
        a=ref['cohorts'][name]
        hh={k:v.hexdigest() for k,v in hashes.items()}
        if not quick or name!='weighted':
            assert all(v==a['hashes'][k] for k,v in hh.items())
            assert events==a['events'] and p-startp==a['events'][f'{CUT}/0']
        info[name]=dict(rows=len(data),hashes=hh,active_at_cut=p-startp,odd_blocks={k:v for k,v in sorted(events.items()) if 0<int(k.split('/')[1])<35-int(k.split('/')[0])},events_match=events==a['events'])
    count=sum(x['rows'] for x in info.values())
    if not quick:
        assert count==ref['rows']==103737 and info['weighted']['active_at_cut']==102400
        assert rh.hexdigest()==ref['raw_sha'] and sig.hexdigest()==ref['DP_sha']
    return dict(rows=count,cohorts=info,raw_sha=rh.hexdigest(),DP_sha=sig.hexdigest(),programs=['stream','split_step'],
                discrepancies=0,failed_reversals=0),src[:p],dst[:p]



# Primitive gate layer. All linear holds and basis changes are restored.
# A polynomial actor is always in the ordinary X basis except at explicit splits.
def flatten(u):
    return [w for pair in u for w in pair]

def cross(s,f,z,t):
    # R23 optimized middle tensor. No variable on a free input.
    for cf,zf,col in B.cross_plan(len(z),len(t),len(f)-1,0):
        a,end=B.hold(s,f,cf);b,close=B.hold(s,flatten(z),zf)
        ag.spread(s,a,b,flatten(t),col)
        close();end()

def scale_digit(s,f,x,divide,old=None,delay=False):
    """Scale by f mod q or its inverse. Unpaid direct signs span a real phase
    and are paid only from x restored at the corresponding return instruction."""
    B.split(s,f)
    h=B.mul_digit(s,f[:2],x,divide)
    if divide or not delay:
        pt.narrow(s,f[:2],[(x,(h[:12],h[12:]),not divide,divide)],True)
        h=None
    B.split(s,f,True)
    if old is not None:pt.pay(s,old,B.both(x))
    return h

def triangle(s,f,reg,divide,book=None):
    if not reg:return []
    if len(reg)==1:
        return [scale_digit(s,f,reg[0],divide,book[0] if book else None,book is None)]
    cut,a,b=B.tri_dp(len(reg),len(f)-1)[1]
    def left():
        return triangle(s,f,reg[:cut],divide,book[:cut] if book is not None else None)
    def right():
        return triangle(s,f,reg[cut:],divide,book[cut:] if book is not None else None)
    if divide:
        u=left();cross(s,f,reg[cut-a:cut],reg[cut:cut+b]);v=right()
    else:
        v=right();cross(s,f,reg[cut-a:cut],reg[cut:cut+b]);u=left()
    return u+v

def vdm(rows,cols):
    v=np.ones((rows,cols),Z)
    for k in range(1,cols):v[:,k]=mul(v[:,k-1],np.arange(rows,dtype=Z))
    return v

def matmul(a,b):
    return B.linear_mat(a.astype(Z),b.astype(Z))

def liftq(v,k):
    t=zero(2*k,v.shape[1]);t[:min(len(v),len(t))]=v[:len(t)]
    return B.from_q(t)

def basis_q(v,k):
    h=max(len(v),2*k)
    t=zero(h+(h%2),v.shape[1]);t[:len(v)]=v
    return B.by_q(t)[:2*k]

def columns_square(v,n):
    t=zero(2*len(v),v.shape[1]);t[::2]=sq(v)
    # The separately multiplied d[0],d[1] are not known constants.
    return basis_q(t,n),basis_q(np.roll(t,1,axis=0),n)

@cache
def plan(deg,l,h,off,mx,first,squared,band=False,n=0):
    """Rows for [q^off A (sum_{i=l}^{h-1} q^i w_i)^power]_{first:mx}.
    If band, compose the output columns with square and d0+X*d1,
    but charge the two scalar products by the actual d wires.
    """
    assert deg>=0 and 0<=l<h and first<mx
    r=2 if squared else 1
    skip=off+r*l;a=h-l
    count=deg+1+r*(2*a-1)
    assert skip<mx and (not band or n>2*first)
    v=vdm(count,count)
    src=matmul(v[:,:2*a],B.x_basis_mat(2*a))
    ca=v[:,:deg+1]
    cols=basis_q(B.gauss(v),mx-skip)
    pre=zero(2*mx,count);pre[2*skip:]=cols;cols=pre[2*first:]
    if band:
        cs=columns_square(B.from_q(cols),n-2*first)
    else:cs=(cols,)
    result=[]
    for i in range(count):
        fields=[tuple(map(int,c[:,i])) for c in cs]
        if any(any(t) for t in fields):
            result.append((tuple(map(int,ca[i])),tuple(map(int,src[i])),fields))
    return result

def shear_range(s,a,x,off,l,h,first,n):
    assert off+2*l>=h
    dst=flatten(x[first:n])
    for cf,uf,(col,) in plan(len(a)-1,l,h,off,n,first,True):
        f,done=B.hold(s,a,cf);u,end=B.hold(s,flatten(x[l:h]),uf)
        sqrt_words(s,[u],True);ag.spread(s,f,u,dst,col);sqrt_words(s,[u])
        end();done()

def shear(s,a,x,off,up):
    """Gates for additive shear with qG (off=1) or Fn on positive W.
    Use disjoint dyadic source/target ranges, ascending only for the solve."""
    k=len(x);p=0 if off else 1;segments=[]
    while 2*p+off<k:
        h=min(2*p+off,(k-off+1)//2)
        assert h>p
        segments.append((p,h,off+2*p));p=h
    for l,h,j in (segments if up else reversed(segments)):
        shear_range(s,a,x,off,l,h,j,k)

def high(s,d,x,b):
    n=len(x)
    for j in range(max(1,b//2),b):
        if 2*j<b:
            r27.border(s,d,x[2*j+1],x[j][1])
        else:
            assert 2*j<n
            s.emit_bipartite(B.both(d),B.both(x[j]),sum(flatten(x[2*j:2*j+2]),[]),r27.net(2*j+1<n))

def band(s,a,x,d,b,squared):
    n=len(x);k=(n+1)//2
    assert b<k<=2*b
    r=2 if squared else 1;off=int(squared)
    h=(k-off+r-1)//r;l=0
    while off+r*l+(len(a)-1+r)//2<b:l+=1
    # In this implementation x[0] carries d. Degrees certify no access.
    assert 1<=l<h<=2*b and (not squared or h<=b)
    dst=flatten(x[2*b:])
    for ca,cz,cols in plan(len(a)-1,l,h,off,k,b,squared,True,n):
        A,done=B.hold(s,a,ca);z,end=B.hold(s,flatten(x[l:h]),cz)
        if squared:sqrt_words(s,[z],True)
        v=s.alloc(12);B.xorprod(s,A,z,v)
        sqrt_words(s,[v],True)
        for u,w in zip(d,cols):
            if any(w):ag.spread(s,u,v,dst,w)
        sqrt_words(s,[v])
        signs=s.hmr(v);B.payprod(s,A,z,signs);s.settle(signs)
        if squared:sqrt_words(s,[z])
        end();done()

def border_fn(s,fn,x):
    """[Fn W0^2]_{1:b}, W0=1/(Fn mod q). Never materialize its two
    components simultaneously. This is also the branch offset of the inverse.
    """
    if len(x)<=1:return
    B.split(s,fn);p,n,t=B._open_inv_tower(s,fn[:2])
    for c in range(2):
        if c==0:B.add(s,fn[1],fn[0])
        u=s.alloc(12);B.xorprod(s,p,fn[c],u)
        if c==0:B.add(s,fn[1],fn[0])
        B.split(s,fn,True)
        sqrt_words(s,[u],True)
        m0=np.pad(np.eye(len(fn),dtype=Z),((2*c,0),(0,0)))
        v=basis_q(m0,len(x))[2:]
        for j,w in enumerate(fn):
            if v[:,j].any():ag.spread(s,w,u,flatten(x[1:]),tuple(map(int,v[:,j])))
        sqrt_words(s,[u]);B.split(s,fn)
        if c==0:B.add(s,fn[1],fn[0])
        old=s.hmr(u);B.payprod(s,p,fn[c],old);s.settle(old)
        if c==0:B.add(s,fn[1],fn[0])
    B._close_inv_tower(s,fn[:2],p,n,t)
    B.split(s,fn,True)

@cache
def ext_square():
    return B.g.cx_ops_for_rows(B.g.rows_from_cols(
        [B.g.mul24(1<<j,1<<j) for j in range(24)]))

def prepare_band(s,f,x,b):
    """Self-contained provisional d=(f0^2*y0)^-1. Restore y0 immediately.
    No uncomputed inverse is left across the update of y[1:]."""
    B.split(s,f);c=f[:2];y=x[0]
    s.apply_linear(B.both(c),ext_square())
    signs=B.mul_digit(s,c,y,False)
    s.apply_linear(B.both(c),ext_square()[::-1])
    B.split(s,f,True)
    B.inv24_inplace(s,y)
    band(s,f,x,y,b,False)
    B.inv24_inplace(s,y)
    B.split(s,f);s.apply_linear(B.both(c),ext_square())
    h=B.mul_digit(s,c,y,True)
    pt.narrow(s,c,[(y,(h[:12],h[12:]),False,True)],True)
    s.apply_linear(B.both(c),ext_square()[::-1]);B.split(s,f,True)
    pt.pay(s,signs,B.both(y))

def point(s,reg,b,rev=None):
    i=CUT;f=reg[:i+1];g=reg[i+1:2*i+1]
    x=[reg[t:t+2] for t in range(2*i+1,len(reg),2)]
    y=x[0];fn=y+g;split=b<(len(x)+1)//2;parts=Counter()
    def bill(name,fn,*args):
        t=s.t_count();v=fn(*args);parts[name]+=s.t_count()-t
        assert s.live==852 and not any(s.v[z] for z in s.spare)
        return v
    if rev is None:
        if split:bill('project_FY_and_provisional_pivot',prepare_band,s,f,x,b)
        t1=bill('multiply_F',triangle,s,f,x[:b],False)
        bill('qG_shear',shear,s,g,x[:b],1,True)
        h=bill('pivot_scale',scale_digit,s,f,y,False,None,True)
        bill('pivot_reciprocal',B.inv24_inplace,s,y)
        if split:bill('project_qGW2',band,s,g,x,y,b,True)
        bill('middle_or_high',high,s,y,x,b)
        adv=bill('FG',B.advance_fg,s,y,f,g)
        bill('Fn_positive',shear,s,fn,x[:b],0,False)
        bill('Fn_boundary',border_fn,s,fn,x[:b])
        t2=bill('divide_F',triangle,s,f,x[1:b],True)
        return fn+f+flatten(x[1:]),(t1,h,adv,t2),dict(parts)
    t1,h,adv,t2=rev
    bill('divide_F',triangle,s,f,x[1:b],False,t2)
    bill('Fn_boundary',border_fn,s,fn,x[:b])
    bill('Fn_positive',shear,s,fn,x[:b],0,True)
    bill('FG',B.retreat_fg,s,y,f,g,adv)
    bill('middle_or_high',high,s,y,x,b)
    if split:bill('project_qGW2',band,s,g,x,y,b,True)
    bill('pivot_reciprocal',B.inv24_inplace,s,y)
    bill('pivot_scale',scale_digit,s,f,y,True,h)
    bill('qG_shear',shear,s,g,x[:b],1,False)
    bill('multiply_F',triangle,s,f,x[:b],True,t1)
    if split:bill('project_FY_and_provisional_pivot',prepare_band,s,f,x,b)
    return dict(parts)

def physical(src,dst,b):
    n=len(src);s=B.g.ExactGateSim(B.pack(src.T),n,28,852);before=s.v.copy()
    reg=[list(range(12*j,12*(j+1))) for j in range(71)]
    out,book,p1=point(s,reg,b)
    B.equal_sim(s,out,dst.T)
    mid=s.next_mid;ops=s.ops.copy();a=s.t_count();pending=len(s.hmr_targets)
    phase=ag.phase_probe(s,852);after=s.ops.copy()
    p2=point(s,reg,b,book)
    rec=ag.measurement(s,before,phase,ops,mid,n,a,s.t_count()-a,after)
    assert s.v==before and not s.hmr_targets and not s.hmr_paid
    assert s.live==852 and s.peak<=880 and s.hmr_checked_lanes==n*s.next_mid
    assert a==sum(p1.values()) and s.t_count()-a==sum(p2.values())
    rec.update(input_sha=sha(src),output_sha=sha(dst),pending_at_phase=pending,final_pending=0,
               full_roundtrip_T=s.t_count(),live_Q=852,b=b,forward_parts=p1,return_parts=p2)
    print('GATES',b,n,s.peak,a,s.t_count()-a,s.t_count(),rec['sign_lane_pairs'],flush=True)
    return rec


def probes(i):
    n=21;length=35-i;rng=np.random.default_rng(128991+i)
    f=rng.integers(0,4096,(i+1,n),dtype=Z)
    g=rng.integers(0,4096,(i,n),dtype=Z)
    y=rng.integers(0,4096,(length,2,n),dtype=Z)
    f[:,:3]=0;f[0,0]=f[1,1]=f[0,2]=f[1,2]=1
    y[0,:,:3]=f[:2,:3]
    src=np.vstack((f,g,y.reshape(2*length,n))).T.copy()
    fq=B.q_pack_words(f,i//2+1);gq=B.q_pack_words(g,(i+1)//2)
    fn,_=m.step(fq,gq,y,0)
    dst=np.vstack((B.q_unpack_words(fn,i+2),f,y[1:].reshape(-1,n))).T
    return src,dst

def index_study():
    """Independent arithmetic check on all lengths/odd jumps. Keep d fixed
    within an affine fibre and track (mapping minus identity)^j.
    """
    cases=0;rank_tests=0;max_index=0;witness=None
    rng=np.random.default_rng(763027)
    for L in range(1,36):
        for e in range((L-1)//2+1):
            n=L-e;r=e+1;k=(n+1)//2
            # One nonzero q^j representative for every ideal layer.
            count=n-r
            if count==0:continue
            f=rng.integers(0,4096,((35-L)//2+1,2,count),dtype=Z)
            g=rng.integers(0,4096,((36-L)//2,2,count),dtype=Z)
            if (35-L)%2==0:f[-1,1]=0
            elif len(g):g[-1,1]=0
            f[0,0]|=1
            if L==35:f[0,0]=1;f[0,1]=0
            d=rng.integers(0,4096,(r,2,count),dtype=Z);d[0,0]|=1
            xx=zero(n,2,count);pos=np.arange(r,n,dtype=Z)
            xx[pos,0,np.arange(count)]=1
            trace=[r];calls=0
            while pos[0]<n:
                w=solve_piece(xx,f,g,r,k,False,None)
                out=np.zeros_like(xx);accum(out,d,w,0,0)
                pos=np.minimum(2*pos,n)
                eq(m.order(out),pos)
                trace.append(int(pos[0]));calls+=1
                rank_tests+=count;xx=out
            assert calls==((n-1)//r).bit_length()
            cases+=1
            if calls>max_index or n==35:
                max_index=calls
                witness=dict(L=L,e=e,n=n,orders_zero_clipped=trace,rank_bits=24*(k-r),
                             order_of_linear_part=1<<(calls-1).bit_length())
    return dict(nontrivial_shapes=cases,valuations_checked=rank_tests,max_index=max_index,
                witness=witness,linear_part='fixed d,F,G and variation in q^r; before stripping q^r',
                rank_bits='24*(ceil(n/2)-r)',index='min j: 2^j * r >= n')



def limits(base,lift):
    """A cost obstruction for these exact subroutines, not a lower bound
    for arbitrary implementations. Ignore all non-diagonal arithmetic.
    """
    t=lift['b']
    c1=42*B.tri_dp(t,CUT)[0];c2=42*B.tri_dp(t-1,CUT)[0]
    def infer(key,c,n):
        values=[]
        for r in ('forward_parts','return_parts'):
            a=lift[r][key]-c
            assert a%n==0
            values.append(a//n)
        return values
    dm=infer('multiply_F',c1,t);dd=infer('divide_F',c2,t-1)
    for rec in (base,lift):
        u=rec['b']
        for k,r in enumerate(('forward_parts','return_parts')):
            assert rec[r]['multiply_F']==dm[k]*u+42*B.tri_dp(u,CUT)[0]
            assert rec[r]['divide_F']==dd[k]*(u-1)+42*B.tri_dp(u-1,CUT)[0]
    # Even granting projection for every cut down to the quartile,
    # these diagonals alone can rule out this particular implementation.
    small=[(35-i+3)//4 for i in range(1,33)]
    cost=sum(dm)*sum(small)+sum(dd)*(sum(small)-len(small))
    return dict(from_i=1,through_i=32,forward_pair_per_digit_T=dm,second_pair_per_digit_T=dd,
                digits_multiply=sum(small),digits_divide=sum(small)-len(small),
                only_two_diagonals_T=cost,indicative_front_budget_T=120380,
                over_front_budget_T=cost-120380,
                restriction='Only this code with R12 digit and R11 repayment, all simple clocks, b>=ceil(L/4). No bound on other methods.')

def run():
    k=(36-CUT)//2;b=(k+1)//2
    print('PREFLIGHT',CUT,k,b,flush=True)
    src,dst=probes(CUT)
    smoke={}
    smoke_rows=len(src)
    for z in (k,b):
        rr=physical(src,dst,z)
        print('PARTS',rr['forward_parts'],rr['return_parts'],flush=True)
        smoke[z]=rr
    print('FLOOR',limits(smoke[k],smoke[b]),flush=True)
    study=index_study()
    print('ALGEBRA',study,flush=True)
    quick,_,_=validate(True)
    print('DIRECTED',quick['rows'],flush=True)
    words,src,dst=validate()
    print('WORDS',words['rows'],len(src),flush=True)
    gc.collect()
    base=physical(src,dst,k)
    gc.collect()
    lift=physical(src,dst,b)
    for record in (base,lift):
        for label in ('forward_ops','return_ops','forward_T','return_T','peak_Q','pending_at_phase'):
            assert record[label]==smoke[record['b']][label]
    assert base['input_sha']==lift['input_sha'] and base['output_sha']==lift['output_sha']
    floors=limits(base,lift)
    delta=base['full_roundtrip_T']-lift['full_roundtrip_T']
    port=dict(i=CUT,n=35-CUT,k=k,b=b,rows=len(src),excluded=words['rows']-len(src),
        premise='Active simple cut only. (F,G,Y) -> (dF+qG,F,(Y+dW^2)/q). No supplied pivot, W or control label.',
        basis='F,G in X and Y in q digits; 71 little-endian 12-bit data words. Host external phase probe on 852 wires.',
        reference='Our full physical realization of the R27 half-window with R23 cross, R12 diagonal and R11 HMR. Same FG, pivot and low routines.',
        half=base,short_window=lift,local_delta_T=delta,
        local_forward_delta_T=base['forward_T']-lift['forward_T'],
        local_return_delta_T=base['return_T']-lift['return_T'],
        supplemental_nongeneric_probes=smoke_rows,unit_trace='Trials include constant, X, 1+X and random local states; separate from cohorts.')
    sources={str(Path(u).relative_to(m.LAB)).replace(chr(92),'/'):m.checksum(Path(u))
             for u in (m.__file__,r27.__file__,B.__file__,B.r16.__file__,HERE.parent/'receipts'/'product.json')}
    pending=['coherent selection, exceptional odd jumps and all stop clocks on gates',
             'all other R27 transitions wired from moments, terminal involution and full benchmark phase',
             'qualification of a complete implementation']
    out=dict(VERIFIED=dict(license='Apache-2.0',words=words,operator_checks=study,isolated=port,
             conditional_diagonal_ledger=floors,sources=sources),
             PROJECTED=dict(build=False,net_saving=None,new_score=None,full_T=None,full_Q=None,
             official_run=False,upload=False,missing=pending))
    receipt=HERE/'receipt.json'
    receipt.write_text(json.dumps(out,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8',newline='\n')
    handoff=dict(license='Apache-2.0',owner='max_translate',
        result='Two disjoint projections and contracted F window. Isolated simple transition only.',
        build=False,net_saving=None,new_score=None,full_T=None,full_Q=None,official_run=False,upload=False,
        script_sha256=m.checksum(HERE/'check.py'),receipt_sha256=m.checksum(receipt),
        word_rows=words['rows'],raw_sha=words['raw_sha'],DP_sha=words['DP_sha'],
        gate_i=CUT,gate_rows=len(src),weighted=words['cohorts']['weighted']['active_at_cut'],
        old_total_T=base['full_roundtrip_T'],local_total_T=lift['full_roundtrip_T'],local_delta_T=delta,
        peak_Q=lift['peak_Q'],local_sign_lane_pairs=lift['sign_lane_pairs'],
        entry='point(s,reg,b,rev=None)',diag_only_T=floors['only_two_diagonals_T'],missing=pending)
    (HERE/'handoff.json').write_text(json.dumps(handoff,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8',newline='\n')
    print('RECEIPT',m.checksum(receipt),delta,floors,flush=True)

if __name__=='__main__':run()
