# SPDX-License-Identifier: Apache-2.0
"""A two-pivot right transducer, delayed residual and second window.
Read-only imports from the previous council and Neon gate simulator.
Run only with the round guard. No challenge files or writers.
"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import shared as sh
from pivot import TestSim,bitpack,g,inv_into,zero,xorprod as mac,payprod as bill,add
from chart import triangular,cross,pack,axpy,hold,vdm,powrow
from collections import Counter
import json,hashlib
np,mul,sq,I=sh.np,sh.mul,sh.sq,sh.I
ROOT=Path(__file__).resolve().parent
SQ=g.norm_cols(12,1)[0]
 

def cxw(s,ctrl,x,y):
    for i,j in zip(x,y,strict=True):s.ccx(ctrl,i,j)
def swapc(s,ctrl,x,y):
    add(s,x,y);cxw(s,ctrl,y,x);add(s,x,y)
def release_mask(s,w,ctrl,x):
    ms=s.hmr(w)
    for m,i in zip(ms,x):s.pay_cz(m,ctrl,i)
    s.settle(ms)
def pay_add(s,ms,w):
    for m,i in zip(ms,w,strict=True):s.pay_z(m,i)
def scale(s,x,f,recip):
    v=s.alloc(len(x));mac(s,x,f,v);s.swap(x,v)
    ms=s.hmr(v);bill(s,x,recip,ms);s.settle(ms)
def norm(s,x):
    bas=g.quad_basis(12);lo,hi=x[:6],x[6:]
    s.apply_linear(x,bas['to_ops'])
    n=s.alloc(6)
    for a,col in zip((lo,hi),g.norm_cols(6,bas['delta'])):s.xor_linear_cols(a,n,col)
    mac(s,lo,hi,n)
    def finish():
        s.erase_norm_hmr(lo,hi,n,bas['delta'],6);s.apply_linear(x,bas['from_ops'])
    return n,finish

def short_inverse(s,x):
    # Recompute the 6-bit reciprocal for payment instead of retaining 18 qubits.
    n,close=norm(s,x);iv,done=inv_into(s,n)
    z=s.alloc(12);lo,hi=x[:6],x[6:]
    add(s,hi,lo);mac(s,lo,iv,z[:6]);mac(s,hi,iv,z[6:]);add(s,hi,lo)
    done();close();bas=g.quad_basis(12)
    s.apply_linear(z,bas['from_ops'])
    def finish():
        s.apply_linear(z,bas['to_ops'])
        masks=s.hmr(z)
        n1,close1=norm(s,x);iv1,done1=inv_into(s,n1)
        add(s,hi,lo);bill(s,lo,iv1,masks[:6]);bill(s,hi,iv1,masks[6:]);add(s,hi,lo)
        s.settle(masks);done1();close1()
    return z,finish

def reciprocal(s,x):
    # x <- x^-1, with 0 fixed. Release the old norm against the new one.
    n,close=norm(s,x);iv,done=inv_into(s,n)
    lo,hi=x[:6],x[6:]
    add(s,hi,lo);scale(s,lo,iv,n);scale(s,hi,iv,n);done()
    s.apply_linear(x,g.quad_basis(12)['from_ops'])
    n1,close1=norm(s,x);iv1,done1=inv_into(s,n1)
    add(s,iv1,n);s.release(n);done1();close1()

def quotient(s,t,b,x,back,enable,skip=None):
    """b <- b/t+x if enabled and t nonzero. skip suppresses only +x."""
    z=s.alloc();zero(s,t,z,enable)
    def offset():
        if enable is None:s.x(z)
        else:s.cx(enable,z)
        if skip is None:cxw(s,z,x,b)
        else:
            c=s.alloc();s.x(skip);s.ccx(skip,z,c)
            cxw(s,c,x,b)
            m=s.hmr(c);s.pay_cz(m[0],skip,z);s.settle(m);s.x(skip)
        if enable is None:s.x(z)
        else:s.cx(enable,z)
    if back:offset()
    if enable is None:den=t
    else:
        den=s.alloc(12);cxw(s,enable,t,den);s.x(den[0]);s.cx(enable,den[0])
    s.cx(z,den[0])
    iv,done=(inv_into if enable is None else short_inverse)(s,den)
    scale(s,b,den if back else iv,iv if back else den)
    done();s.cx(z,den[0])
    if enable is not None:
        s.cx(enable,den[0]);s.x(den[0]);release_mask(s,den,enable,t)
    if not back:offset()
    zero(s,t,z,enable);s.release(z)

def middle(s,t,h,r,d,x,y,z,p,q,jump,enable):
    # t0=t for ordinary steps, 0 on a jump. h=x+k for active pivots.
    act=s.alloc()
    if enable is None:s.x(act)
    else:s.cx(enable,act)
    s.cx(jump,act)
    t0=s.alloc(12);cxw(s,act,t,t0)
    z0=s.alloc(12);add(s,z,z0);mac(s,y,h,z0);mac(s,q,t0,z0)
    add(s,x,h)
    k2=s.alloc(12);s.xor_linear_cols(h,k2,SQ);mac(s,h,k2,z0)
    s.xor_linear_cols(h,k2,SQ);s.release(k2)
    y0=s.alloc(12);s.xor_linear_cols(h,y0,SQ)
    add(s,x,h);add(s,y,y0);mac(s,x,h,y0);mac(s,p,t0,y0)
    mac(s,t0,y0,r)
    # On a jump use the other shear, and leave the zero r untouched.
    swapc(s,jump,y0,z0)
    if enable is None:mac(s,t,z0,d)
    else:
        cxw(s,jump,t,t0);mac(s,t0,z0,d);cxw(s,jump,t,t0)
    swapc(s,jump,y0,z0)
    m=s.hmr(y0);n=s.hmr(z0)
    pay_add(s,m,y);bill(s,x,h,m);bill(s,p,t0,m)
    pay_add(s,n,z);bill(s,y,h,n);bill(s,q,t0,n)
    add(s,x,h);s.pay_linear_hmr(h,m,SQ)
    k2=s.alloc(12);s.xor_linear_cols(h,k2,SQ);bill(s,h,k2,n)
    s.xor_linear_cols(h,k2,SQ);s.release(k2);add(s,x,h)
    s.settle(m);s.settle(n);release_mask(s,t0,act,t)
    s.cx(jump,act)
    if enable is None:s.x(act)
    else:s.cx(enable,act)
    s.release(act)

def cell(s,E,D,Q,back=False,enable=None):
    """Regular [a,h,c,w], jump [0,h,b,v2], single [a,h,0,res], gap [0,E2,0,E3]."""
    a,b,c,d=E[:4];x,y,z=D[:3];p,q=Q[:2]
    j=s.alloc();zero(s,a,j,enable)
    def enter():
        swapc(s,j,a,b);swapc(s,j,b,c)
    def exit_():
        swapc(s,j,b,c);swapc(s,j,a,b)
    if back:
        quotient(s,c,d,x,True,enable,j);swapc(s,j,a,c)
    else:
        enter();quotient(s,a,b,x,False,enable)
    middle(s,a,b,c,d,x,y,z,p,q,j,enable)
    if back:
        quotient(s,a,b,x,True,enable);exit_()
    else:
        swapc(s,j,a,c);quotient(s,c,d,x,False,enable,j)
    zero(s,a,j,enable);s.release(j)

def to_pair(s,E,back=False):
    """Complete a normalized pair when regular. The one-step escape is reversible."""
    a,h,c,w=E[:4]
    j=s.alloc();zero(s,a,j)
    if back:s.swap(h,c);s.swap(c,w)
    else:swapc(s,j,c,w)
    s.cx(j,a[0])
    iv,done=inv_into(s,a)
    if back:scale(s,w,iv,a)
    else:scale(s,c,iv,a)
    # On either zero-first branch both operations are an identity.
    s.x(j);m=s.alloc(12);cxw(s,j,w,m)
    if back:add(s,m,h)
    mac(s,h,m,c)
    if not back:add(s,m,h)
    release_mask(s,m,j,w);s.x(j)
    if back:scale(s,c,a,iv)
    else:scale(s,w,a,iv)
    done();s.cx(j,a[0])
    if back:swapc(s,j,c,w)
    else:s.swap(c,w);s.swap(h,c)
    zero(s,a,j);s.release(j)

def product2(s,X,Y,T):
    """T ^= (X*Y) mod z^n, len(Y)=2. No extra storage."""
    n=len(X)
    assert n==len(T) and len(Y)==2
    if n<=2:
        for i in range(n):
            for j in range(i+1):mac(s,X[i-j],Y[j],T[i])
        return
    for z,col in enumerate(vdm(n+1)):
        x,ex=hold(s,X,powrow(z,n));y,ey=hold(s,Y,[1,z])
        k=next(i for i,c in enumerate(col[:n]) if c)
        def spread():
            for i,c in enumerate(col[:n]):
                if i!=k and c:axpy(s,T[k],T[i],sh.M.div(c,col[k]))
        spread()
        if col[k]!=1:
            from chart import ops
            s.apply_linear(T[k],ops(sh.M.inv(col[k])))
        mac(s,x,y,T[k])
        if col[k]!=1:s.apply_linear(T[k],ops(col[k]))
        spread();ey();ex()

def basis(s,pair,D,Q,back=False,f=None):
    """D[1..k] <-> P[1..k], P=DV+z^2 QU. On f=0 take U=0,V=1."""
    n=len(D)
    terms=pair
    if f is not None:
        terms=[s.alloc(12) for _ in range(4)]
        for a,b in zip(pair,terms):cxw(s,f,a,b)
    def times():
        for i in (range(n) if back else reversed(range(n))):
            for j,t in enumerate(terms[2:],1):
                if i==j-1:add(s,t,D[i])
                elif i>=j:mac(s,t,D[i-j],D[i])
    if not back:times()
    product2(s,Q[:n-1],terms[:2],D[1:])
    if back:times()
    if f is not None:
        for t,x in zip(terms,pair):release_mask(s,t,f,x)

def low(s,pair,D,f):
    """L=U/P mod z^4 for valid pivots, 0 otherwise. Clean by increasing dependencies."""
    L=[s.alloc(12) for _ in range(4)]
    for i,r in enumerate(L):
        if i<2:cxw(s,f,pair[i],r)
        for j in range(i):mac(s,L[j],D[i-j-1],r)
    def finish():
        for i in range(3,-1,-1):
            m=s.hmr(L[i])
            if i<2:
                for k,v in zip(m,pair[i]):s.pay_cz(k,f,v)
            for j in range(i):bill(s,L[j],D[i-j-1],m)
            s.settle(m)
    return L,finish

def transport(s,pair,D,Q,high,f,back=False):
    """Update high E4..E7 in place, assuming the normalized pair in E0..E3."""
    assert len(D)==7 and len(high)==4
    if back:triangular(s,D,high,1)
    basis(s,pair,D,Q,False,f)
    if not back:triangular(s,D,high,1)
    L,finish=low(s,pair,D,f)
    cross(s,D,L,high)
    finish()
    if back:triangular(s,D,high,1,True)
    basis(s,pair,D,Q,True,f)
    if not back:triangular(s,D,high,1,True)

def next_cell(s,pair,D,Q,high,f,back=False):
    """Borrow two compact coefficient ports for Q+ and restore the old chart."""
    basis(s,pair,D[:3],Q)
    to_pair(s,pair,True)
    a,h,c,w=pair
    j=s.alloc();zero(s,a,j)
    swapc(s,j,a,w)
    s.x(j);cxw(s,j,D[0],w);s.x(j)
    # c is the normal discrepancy or the leading jump coefficient.
    # c=0 means the consumer is disabled. Choose a safe 1 for the temporary divide.
    s.x(f);s.cx(f,c[0]);s.x(f)
    iv,done=inv_into(s,c);scale(s,w,iv,c);done()
    reciprocal(s,c)
    swapc(s,j,c,w)
    cell(s,high,D,[c,w],back,f)
    swapc(s,j,c,w)
    iv,done=inv_into(s,c);scale(s,w,iv,c);done()
    reciprocal(s,c)
    s.x(f);s.cx(f,c[0]);s.x(f)
    s.x(j);cxw(s,j,D[0],w);s.x(j)
    swapc(s,j,a,w);zero(s,a,j);s.release(j)
    to_pair(s,pair)
    basis(s,pair,D[:3],Q,True)

def program(s,stage,back=False,watch=None):
    """stage names: compact, normalized, carry, twice. Each is a fixed circuit."""
    regs=[list(range(12*i,12*(i+1))) for i in range(70)]
    E,D,Q=regs[:8],regs[8:15],regs[15:21]
    P,H=E[:4],E[4:]
    log=Counter()
    def charge(key,fn,*args):
        t=s.t_count();fn(s,*args);log[key]+=s.t_count()-t
    def mark(key):
        if watch is not None:watch(s,key)
    if not back:
        charge("first",cell,P,D,Q);mark("compact")
    if stage=="normalized":
        charge("pair",to_pair,P,back)
    if stage in ("carry","twice"):
        f=s.alloc()
        def toggle():zero(s,P[2],f);s.x(f)
        charge("tag",lambda sim:toggle())
        charge("pair",to_pair,P)
        if back and stage=="twice":charge("second",next_cell,P,D,Q,H,f,True)
        charge("carry",transport,P,D,Q,H,f,back)
        if not back:
            mark("with_tail")
            if stage=="twice":charge("second",next_cell,P,D,Q,H,f,False)
        charge("pair",to_pair,P,True)
        charge("tag",lambda sim:toggle())
        s.release(f)
    if back:charge("first",cell,P,D,Q,True)
    s.check_clean()
    return dict(log)


def equal(a,b):
    if not np.array_equal(a,b):
        idx=tuple(np.argwhere(a!=b)[0]);raise AssertionError((idx,a[idx],b[idx]))
def shift(t,k=2):
    return np.vstack((np.zeros((k,t.shape[1]),np.int32),t))
def join(a,b,c,d):
    return sh.plus(sh.prod(a,b),shift(sh.prod(c,d)))
def eye(n):
    return np.ones((1,n),np.int32)
def ref4(F,raw):
    """Test oracle only. Local ordinary Hankel minors from an independent series."""
    a,b,c,d=F[:4]
    single=(a!=0)
    jump=(~single)&(b!=0)
    gap=(~single)&(b==0)
    h=np.where(single,mul(b,I[a]),np.where(jump,mul(c,I[b]),raw[2]))
    t=np.where(single,c^mul(h,b),b)
    n=d^mul(h,c)
    w=np.where(single,np.where(t!=0,mul(n,I[t])^h,n),np.where(jump,mul(n,I[b]),raw[3]))
    cp=np.array([a,h,t,w])
    pair=np.array([a,mul(a,w),h^w,mul(t,I[a])^mul(h,w)])
    pair[:,~single]=np.array([a,b,h,w])[:,~single]
    delta=sq(b)^mul(a,c)
    equal(delta,sq(pair[1])^mul(mul(a,pair[1]),pair[2])^mul(sq(a),pair[3]))
    equal(delta!=0,t!=0)
    cat=np.where(single,np.where(t!=0,0,np.where(w==0,2,3)),np.where(gap,4,1))
    return cp,pair,delta,cat

def refs(X):
    E=X[:8];D=np.vstack([eye(X.shape[1]),X[8:15]]);Q=X[15:21]
    F=sh.oracle(D,Q,E)
    cp,pair,delta,cat=ref4(F,E)
    a,u,v,w=pair
    V=np.vstack([eye(len(a)),v,w]);U=pair[:2]
    P=join(D,V,Q,U)
    q=mul(I[delta],np.array([a,u^mul(a,v)]))
    p=mul(I[delta],sq(a))[None,:]
    Q2=join(D,q,Q,p)
    ok=delta!=0
    rem=sh.plus(sh.prod(P,E),U)
    assert not rem[:4,ok].any()
    H=sh.series(rem[4:8],D,4)
    H[:,~ok]=E[4:8,~ok]
    cp2,_,_,cat2=ref4(sh.oracle(P,Q2,H),H)
    cp2[:,~ok]=H[:,~ok];cat2[~ok]=5
    if ok.any():
        h0=sh.plus(sh.prod(V,F),U)
        h1=sh.plus(sh.prod(q,F),p)
        assert not h0[:4,ok].any() and not h1[:2,ok].any()
        equal(sh.series(h0[4:8,ok],h1[2:6,ok],4),sh.oracle(P[:,ok],Q2[:,ok],H[:,ok]))
    out={name:X.copy() for name in ('compact','normalized','with_tail','carry','twice')}
    for k,W in out.items():
        W[:4]=pair if k in ('normalized','with_tail') else cp
        if k in ('with_tail','carry'):W[4:8]=H
        if k=='twice':W[4:8]=cp2
    return out,cat,cat2

def simulate(X,stages=('compact','normalized','carry','twice')):
    out,cat,cat2=refs(X)
    ans={}
    for step in stages:
        def compare(s,k):
            expected=pack(out[k])
            if s.v[:840]!=expected:
                i=next(i for i,v in enumerate(expected) if s.v[i]!=v)
                bit=(s.v[i]^expected[i]);sample=(bit&-bit).bit_length()-1
                w=i//12
                actual=sum(((s.v[12*w+j]>>sample)&1)<<j for j in range(12))
                raise AssertionError((step,k,w,sample,actual,out[k][w,sample],X[:21,sample],cat[sample],cat2[sample]))
        s=TestSim(X,49,840)
        init=s.v.copy()
        log=program(s,step,watch=compare)
        compare(s,step)
        assert s.phase==0
        forward=s.t_count();mid=s.next_mid;ops=s.ops.copy();peak=s.peak
        phase=0
        for bit in range(1,840,11):s.z_ext(bit,s.one);phase^=s.v[bit]
        before=s.ops.copy()
        rev=program(s,step,True)
        assert s.v==init and phase==s.phase
        assert s.hmr_checked_lanes==X.shape[1]*s.next_mid
        assert s.t_count()==2*forward and log==rev and mid*2==s.next_mid
        ans[step]=dict(forward_T=forward,return_T=s.t_count()-forward,peak_Q=s.peak,
            peak_Q_forward=peak,HMR_forward=mid,HMR_return=s.next_mid-mid,max_pending_HMR=s.hmr_peak,
            components_each=log,ops_forward=dict(ops),ops_return=dict(s.ops-before))
    return ans,out,cat,cat2

def synthetic():
    # Deliberately cover both singular levels and test every field word in the first pivot.
    n=4096
    rng=np.random.default_rng(358021)
    X=rng.integers(0,n,(70,6*n),dtype=np.int32)
    a,b,c,d=X[:4]
    a[:n]=np.arange(n)
    a[n:3*n]=0;b[n:2*n]=np.arange(n);b[2*n:3*n]=0
    a[3*n:5*n]=np.arange(2*n)%4095+1
    x,y,z=X[8:11];p,q=X[15:17]
    k=mul(b,I[a]);h=k^x
    c[3*n:5*n]=mul(a,y^mul(x,h)^sq(k)^mul(p,a))[3*n:5*n]
    d[4*n:5*n]=mul(a,z^mul(y,h)^mul(k,sq(k))^mul(q,a))[4*n:5*n]
    a[5*n:]=0;b[5*n:]=np.arange(n)
    X[8:21,5*n:]=0
    return X



def first(D,Q,E):
    """Polynomial scalar formulas only. No F prefix. h=0 denotes termination."""
    a,b,c,d=sh.resize(E,4)[:4];x,y,z=sh.resize(D,4)[1:4];p,q=sh.resize(Q,2)[:2]
    k=mul(np.where(a!=0,b,c),I[np.where(a!=0,a,b)])
    h=x^k
    t=np.where(a!=0,c^mul(a,y^mul(x,h)^sq(k)^mul(p,a)),b)
    num=np.where(a!=0,d^mul(a,z^mul(y,h)^mul(k,sq(k))^mul(q,a)),d^mul(b,y^mul(x,h)^sq(k)))
    w=np.where(a!=0,np.where(t!=0,x^mul(num,I[t]),num),mul(num,I[t]))
    step=np.where(E.any(axis=0),1+np.argmax(E!=0,axis=0),0)
    if len(E)>=4:step[(a!=0)&(t!=0)]=2
    return step,h,t,w

def direct(D,Q,E,stats):
    n=E.shape[1];r=len(E)//2
    ans=np.zeros((r,n),np.int32)
    den=np.zeros((r+1,n),np.int32);den[0]=1
    if not r:return ans,den
    steps,H,T,W=first(D,Q,E)
    for k0 in np.unique(steps):
        k=int(k0);mask=steps==k;N=int(mask.sum())
        stats[k]+=N
        if not k:continue
        assert k<=r
        sl=slice(None) if N==n else mask
        A,B,raw=D[:,sl],Q[:,sl],E[:,sl]
        U=np.zeros((k,N),np.int32)
        V=np.zeros((k+1,N),np.int32);V[0]=1
        R=np.zeros_like(U);P=np.zeros((max(1,k-1),N),np.int32)
        if k<=2:
            a=raw[0];h=H[sl];t=T[sl];w=W[sl]
            U[0]=a;V[1]=h
            if k==1:R[0]=I[a]
            else:
                jump=a==0
                U[1]=np.where(jump,t,mul(a,w))
                V[1]^=np.where(jump,0,w)
                V[2]=np.where(jump,w,mul(h,w)^mul(t,I[a]))
                R[0]=np.where(jump,0,I[t])
                R[1]=np.where(jump,I[t],mul(h,I[t]))
                P[0]=mul(a,I[t])
        else:
            t=raw[k-1];assert t.all()
            U[-1]=t;R[k-1]=I[t]
            # E=z^(k-1)*T. The Q term starts at relative degree k+1.
            J=sh.prod(A,mul(raw[k-1:2*k],I[t]))[:k+1]
            V=sh.series(eye(N),J,k+1)
        det=sh.plus(sh.prod(U,R),sh.prod(V,P))
        det[2*k-2]^=1
        assert not det.any()
        A1=join(A,V,B,U);B1=join(A,R,B,P)
        numer=sh.plus(sh.prod(A1,raw),U)
        assert not numer[:2*k].any()
        if k==r:
            ans[:,sl]=U;den[:,sl]=V
        else:
            stop=2*(r-k)
            new=sh.series(numer[2*k:2*r],A,stop)
            u,v=direct(A1[:stop],B1[:stop],new,stats)
            ans[:,sl]=sh.resize(join(U,v,P,u),r)
            den[:,sl]=sh.resize(join(V,v,R,u),r+1)
    return ans,den

def packet(D,Q,E):
    # The same circuit sees fixed ports for E0..E7,D1..7,Q0..5 whenever present.
    # For m<7, E0=E1=0 is guaranteed. Fill the missing ports with occupied spectators.
    m=len(Q)
    z=np.vstack([E[:8],D[1:8],Q[:6],E[8:],D[8:],Q[6:]])
    assert len(z)==70
    if m<7:assert not E[:2].any()
    return z

def word_check(d,q,e,counter):
    n=len(e)//2
    Q=sh.resize(q,max(1,len(q)))
    u,v=direct(d,Q,e,counter)
    uu,vv=sh.right_reference(d,q,e)
    equal(u,uu);equal(v,vv)
    P=join(d,v,Q,u)
    eq=sh.plus(sh.prod(P,e),u)
    assert not eq[:2*n].any()
    recovered=sh.series(u,P,2*n)
    equal(e,recovered)
    return np.vstack([d[1:],q,u,v[1:]])



LABELS=['two_units','jump_two','single_with_zero_next','single_with_nonzero_next','gap_or_terminal','disabled']
STAGES=('compact','normalized','carry','twice')
def counts(a):
    return {k:int(np.sum(a==i)) for i,k in enumerate(LABELS)}
def dig(a):
    return np.ascontiguousarray(a.T,dtype='<u2').tobytes()

def cohort(src,ledger,tag,israw=False):
    hashes={k:hashlib.sha256() for k in ('input',*STAGES)}
    right=hashlib.sha256();steps=Counter();cuts=Counter()
    cats=Counter();nextcats=Counter()
    size=src.shape[1] if israw else len(src)
    # The gate simulator packs 8 small word batches per vector of bitplanes.
    for off in range(0,size,8192):
        end=min(size,off+8192)
        if israw:X=src[:,off:end]
        else:
            X=np.empty((70,end-off),np.int32)
            for i in range(off,end,1024):
                sn=src[i:min(end,i+1024)].T.astype(np.int32)
                result=np.full_like(sn,-1)
                for ids,_,d,_,q,e in sh.packets(sn):
                    X[:,i-off+ids]=packet(d,q,e)
                    cuts[len(q)]+=len(ids)
                    result[:,ids]=word_check(d,q,e,steps)
                assert result.min()>=0
                right.update(dig(result))
        info,verified,firstcat,secondcat=simulate(X,STAGES)
        if not ledger:ledger.update(info)
        assert ledger==info
        cats.update(counts(firstcat));nextcats.update(counts(secondcat))
        hashes['input'].update(dig(X))
        for t in STAGES:hashes[t].update(dig(verified[t]))
        del verified,X
        if off==0 or end==size or end%32768==0:print("VERIFIED",tag,end,"/",size,flush=True)
    assert sum(cats.values())==sum(nextcats.values())==size
    assert nextcats['disabled']==size-cats['two_units']-cats['jump_two']
    ans=dict(rows=size,first=dict(cats),second=dict(nextcats),sha256={k:h.hexdigest() for k,h in hashes.items()},
             HMR_checks={k:(v['HMR_forward']+v['HMR_return'])*size for k,v in ledger.items()})
    if not israw:
        ans.update(cuts=dict(cuts),word_steps_including_termination=dict(steps),word_output_sha256=right.hexdigest(),
                   syndromes_sha256=sh.sha(src))
    return ans

from functools import cache
@cache
def tri(n,d):
    if n<=1 or not d:return 0
    return min(tri(i,d)+tri(n-i,d)+min(d,i)+min(d,n-i)-1 for i in range(1,n))
def screen(ledger):
    # Repeated eager full-tail updates on the all-normal path.
    steps=[]
    for i in range(8):
        m=18+2*i;n=30-4*i;d=min(n+3,m+2)
        # Two separate triangular factors, independently optimized over recursive splits.
        T=tri(n,m+2)+tri(n,m)
        terms=min(d-1,m)+min(d-2,m)
        mixed=min(m,d-1)+1
        cross_terms=min(n,m+2)+3
        steps.append(dict(m=m,n=n,triangle_products=T,basis_once=terms+mixed,
            low_products=6,cross_products=cross_terms))
    triangles=84*sum(x['triangle_products'] for x in steps)
    normalized=8*2*ledger['normalized']['forward_T']
    compact=8*2*ledger['compact']['forward_T']
    basis2=168*sum(x['basis_once'] for x in steps)
    low_and_cross=84*sum(x['low_products']+x['cross_products'] for x in steps)
    floors=dict(triangles=triangles,eight_compact=compact,eight_normalized=normalized,
                full_tail_compact_only=triangles+compact,
                full_tail_normalized_only=triangles+normalized,
                expand_restore_P=basis2,low_cross=low_and_cross,
                all_listed=triangles+normalized+basis2+low_and_cross)
    # A second optimistic tariff: aggregate contiguous pivot intervals before touching
    # their right tail. Give each interval its normalized U,V and residual prefix for free.
    @cache
    def tree(m,r,mode):
        if r==1:return (260,'1')
        if r==2:return (2*ledger['normalized']['forward_T'],'2')
        def split(j):
            a,x=tree(m,j,mode);b,y=tree(m+j,r-j,mode)
            n=2*(r-j);d=min(2*r-1,m+j)
            t=tri(n,m)+tri(n,m+j)+min(n,m+j)+2*j-1
            if mode:
                # A separate in-place multiplication of D by V with a zero extension
                # and a separate Q*U convolution. Grant all their storage and flags.
                t+=2*(tri(d,j)+min(m,d-1)+min(j,d-1)-1)
            return a+b+84*t,'('+x+' '+y+')'
        return min(split(j) for j in range(2,r,2))
    grouped={label:tree(18,17,flag) for flag,label in ((False,'free_P'),(True,'separate_P'))}
    rows=[]
    for Q in range(889,1151):
        a,b=sh.entry_budget(Q,300),sh.entry_budget(Q,290)
        base=a['left_T']+a['root_except_EF_T']+sh.COST+sh.S3
        cap=a['replace_tail_and_right_exclusive_T']
        rows.append(dict(Q=Q,cap_300=cap,cap_290=b['replace_tail_and_right_exclusive_T'],
                         left_T=a['left_T'],eager_compact_gap_T=triangles+compact-cap,
                         eager_compact_score_B=sh.score(Q,base+triangles+compact),
                         eager_listed_score_B=sh.score(Q,base+floors['all_listed']),
                         grouped_separate_P_score_B=sh.score(Q,base+grouped['separate_P'][0])))
    peak=lambda key:max(rows,key=lambda a:a[key])
    return dict(model='Only the stated normal path, fixed independent products at 42 T and both directions, no branch skipping. Not a lower bound for other schedules.',
        eager_detail=steps,eager_T=floors,grouped_T_shape=grouped,width_count=len(rows),
        cap_300_max=peak('cap_300'),cap_290_max=peak('cap_290'),
        minimum_eager_compact_score=min(rows,key=lambda a:a['eager_compact_score_B']),
        widths_sample=[v for v in rows if v['Q'] in (889,906,936,1000,1150)],
        full_T=None,full_Q=None,full_HMR=None,net_saving=None,new_score=None,build=False)

def dump(name,d):
    (ROOT/name).write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False,sort_keys=True)+'\n',encoding='utf-8')
def main():
    source=sh.source();extra=sh.directed()
    assert len(source)==102414 and len(extra)==631
    ledger={};data={}
    for tag,v in [('directed',extra),('synthetic',synthetic()),('historical',source[-14:]),('weighted',source[:-14])]:
        data[tag]=cohort(v,ledger,tag,tag=='synthetic')
    assert data['weighted']['cuts']=={18:102362,17:38}
    assert data['historical']['cuts']=={18:14}
    assert ledger['twice']['peak_Q']==889
    checks={k:sum(c['HMR_checks'][k] for c in data.values()) for k in STAGES}
    word=sum(data[x]['rows'] for x in ('weighted','historical','directed'))
    rows=sum(x['rows'] for x in data.values())
    proj=screen(ledger)
    ver=dict(scope='Fixed 70-word gates on two adjacent 4-word windows. Independently verified direct right recursion and inverse at word level only.',
             source_sha256=sh.sha(source),gate_simulator_sha256=sh.digest(g.__file__),
             hashes_order='uint16 little endian row-major per row, packet layout for gate hashes, [D1..Dm,Q,U,V1..Vr] for word output.',
             weighted=102400,historical=14,directed=631,synthetic=rows-word,gate_rows_each=rows,
             full_word_rows=word,ledger=ledger,cohorts=data,HMR_checks=checks,
             mismatches=dict(value=0,phase=0,HMR=0,scratch=0,inverse=0,word=0))
    dump('receipt.json',dict(VERIFIED=ver,PROJECTED=proj))
    g2=ledger['twice']
    hand=dict(track='astra_cell',input='70 live words with E[0:8],D[1:8],Q[0:6] front ports and occupied remainder. Missing ports at m<7 are spectators on the forced gap branch.',
              output='Two compact four-word windows. Second uses updated residual and (D+,Q+) only when first has degree two. D,Q and all E[8:] restored or unchanged.',
              compatible_with='Normal z chart, deferred residual update. Normalized four-word adapter implemented. No supplied selector.',
              forward_T=g2['forward_T'],return_T=g2['return_T'],peak_Q=g2['peak_Q'],
              HMR=dict(forward=g2['HMR_forward'],backward=g2['HMR_return'],lane_checks=checks['twice']),
              scope='Fixed two-window circuit only. Complete all-jump right recursion tested as classical algebra.',
              verified=dict(rows=rows,word_rows=word,source_sha256=ver['source_sha256'],errors=ver['mismatches'],
                  variants={k:[a['forward_T'],a['return_T'],a['peak_Q']] for k,a in ledger.items()}),
              projected=dict(eager_compact_screen_T=proj['eager_T']['full_tail_compact_only'],full_T=None,full_Q=None,full_HMR=None),
              missing=['Coherent initial physical alignment if not already at the stated ports','Long jumps, exhausted branches and one-step continuations beyond local escape','Remaining tail, chart transport and normalized merges in a complete right circuit'],
              net_saving=None,build=False)
    dump('handoff.json',hand)
    print("VERIFIED",checks,"PROJECTED",proj['eager_T'],proj['grouped_T_shape'],flush=True)
if __name__=='__main__':main()
