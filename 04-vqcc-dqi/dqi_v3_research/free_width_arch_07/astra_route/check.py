# SPDX-License-Identifier: Apache-2.0
r"""A local continued-fraction chart with explicit quotient records. CPU only.
Run from this directory through python -I -B ..\guard.py check.py.
"""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import seven as j
from functools import lru_cache
from collections import Counter
import json
import hashlib

memo = lru_cache(None)
np, mul, sq, I = j.np, j.mul, j.sq, j.I
HERE = Path(__file__).resolve().parent

# M quotes for arithmetic on the ordinary path. None of these are gate counts.
@memo
def inv_plan(n, d):
    """Reciprocal of a polynomial supported at 0..d, to precision n.
    u = g u^2. The two parity windows are transposed convolutions."""
    if n==1:
        return 0,0
    opts=[]
    for h in range((n+1)//2,n):
        c=inv_plan(h,min(d,h-1))[0]
        for e in (0,1):
            start=h+(h-e)%2
            idx=range(start,n,2)
            if not idx or d<e:
                continue
            lo=max(0,(start-d+1)//2)
            hi=idx[-1]//2
            diag=sum(k//2-max(0,(k-d+1)//2)+1 for k in idx)
            # kernel g, input u[lo:hi+1], output idx
            c+=min(diag,hi-lo+len(idx))
        opts.append((c,h))
    return min(opts)

def inv_M(n,d=None):
    return inv_plan(n,n-1 if d is None else min(n-1,d))[0]

@memo
def solve_cost(n):
    # Unit diagonal. One cross per split, l known inputs to n-l destinations.
    if n<=1:
        return 0
    return n-1+min(solve_cost(k)+solve_cost(n-k) for k in range(1,n))

def conv(a,b,n,step=1):
    # Full interpolation or sparse schoolbook, counting only index pairs used.
    a,b=min(a,n),min(b,(n+step-1)//step)
    if a<=0 or b<=0:
        return 0
    return min(a+step*(b-1),sum(min(a,n-step*k) for k in range(b)))

def fold_M(t):
    # f_1 is copied. Each subsequent f_i D_(i-1) has i+1 outputs.
    return sum(i+1 for i in range(2,t+1))

def peel_M(t):
    # D_i[0:2]/D_(i-1)[0:2], 3 products; i-1 more via
    # interpolation after reusing f0 D_(i-1)[1]. Omit q=1 at i=2.
    return sum(3+(i-1 if i>=3 else 0) for i in range(2,t+1))

def delta_M(t,r):
    # delta = [V/F]_(2t,2r). Use V/F literally, or (VF)/F^2.
    n=2*(t+r)
    full=inv_M(n,t)+t+2*r-1
    half=inv_M(t+r,t)+2*t+2*(t+r-1)
    return min(full,half)


@memo
def tri2(n):
    if n<=2:return 0
    return min(tri2(l)+tri2(n-l)+min(l*(n-l)-1,n-1) for l in range(1,n))


def quote(t,r):
    n=2*r
    k=conv(t,t+1,n-2)+conv(2*t,n-2,n-2)
    a=min(conv(n,t+1,n,2),2*conv(r,t+1,r))
    h=conv(t+1,n,n)
    g=conv(t,n-2,n-2)
    e=conv(t+1,n-2,n-2)
    old=delta_M(t,r)
    pq=inv_M(2*t,t)+2*t+min(t*(t+1)//2,2*t-1)+min(t*(t+3)//2,2*t)
    assert t>=2
    return {
        'X':(old,min(k+a,2*h+g)+tri2(n),min(k,g+e)+n+tri2(n)),
        'C':(pq,h+g+n+solve_cost(n),h+g+n+solve_cost(n))}
def matrices(t,mode):
    if mode=='snapshot':return 0
    return fold_M(t-1)+(fold_M(t) if mode=='local' else 0)

def children(mode):
    if mode=='plain':return 'plain','plain'
    return 'snapshot','local'

def pair_price(t,mode):
    return matrices(t,'local' if mode=='plain' else mode)

@memo
def optimum(n,price=69,mode='top',lock=0,restrict='XC'):
    per=sum(inv_M(2*i) for i in range(1,n+1))
    candidates=[((84*per+price*2*n),n)] if not lock or lock==n else []
    lm,rm=children(mode)
    if n>1 and not lock:
        k=optimum(n-1,price,rm,0,restrict)
        candidates.append((k[0]+84*inv_M(2*n)+2*price,(1,k[1],"step")))
    for t in range(max(2,lock),n):
        l=optimum(t,price,lm,lock,restrict)
        k=optimum(n-t,price,rm,0,restrict)
        mat=2*pair_price(t,mode)
        for name,(delta,fw,bw) in quote(t,n-t).items():
            if name not in restrict:continue
            val=l[0]+k[0]+42*(mat+2*delta+fw+bw)+2*price
            candidates.append((val,(l[1],k[1],name)))
    return min(candidates,key=lambda u:u[0])

@memo
def inv_floor(n,d):
    if n==1:return 0
    opts=[]
    for h in range((n+1)//2,n):
        c=inv_floor(h,min(h-1,d))
        for e in (0,1):
            idx=range(h+(h-e)%2,n,2)
            if idx and d>=e:
                c+=min(idx[-1]//2,(d-e)//2)+len(idx)
        opts.append(c)
    ans=min(opts)
    assert ans<=inv_M(n,d)
    if d==n-1:assert ans==inv_M(n)
    return ans

@memo
def tri_floor(n):
    if n<=2:return 0
    return n-2+min(tri_floor(k)+tri_floor(n-k) for k in range(1,n))

def join_floor(t,r):
    n=2*r
    full=inv_floor(2*(t+r),t)+t+n-1
    half=inv_floor(t+r,t)+2*t+2*(t+r-1)
    old=min(full,half)
    pq=inv_floor(2*t,t)+2*t+2*t-1+2*t
    # Kernels, output slices and unit-series dependencies are distinct modules.
    def low(a,p):return p+min(a,p)-1 if p else 0
    k=max(0,min(2*t,2*(n-2)-1))+low(2*t,n-2)
    a=n+min(t+1,r)-1
    h=low(t+1,n);g=low(t,n-2);e=low(t+1,n-2)
    x=2*old+min(k+a,2*h+g)+min(k,g+e)+n+2*tri_floor(n)
    c=2*(pq+h+g+n+solve_cost(n))
    exact=quote(t,r)
    for name,val in [('C',c),('X',x)]:
        off,fw,bw=exact[name]
        assert val<=2*off+fw+bw
    return min((x,'X'),(c,'C'))

@memo
def relaxed(n,mode="top",factor=1):
    opts=[(2*sum(inv_floor(2*i,2*i-1) for i in range(1,n+1)),n)]
    if n>1:
        r=relaxed(n-1,children(mode)[1],factor)
        opts.append((r[0]+2*inv_floor(2*n,2*n-1),(1,r[1],"step")))
    for t in range(2,n):
        lm,rm=children(mode)
        a,b=relaxed(t,lm,factor),relaxed(n-t,rm,factor)
        c,kind=join_floor(t,n-t)
        opts.append((a[0]+b[0]+c+factor*pair_price(t,mode),(a[1],b[1],kind)))
    return min(opts,key=lambda x:x[0])

def unit_inverse(p,n,seed=None):
    """Frobenius recurrence, with the same parity diagonals as inv_plan."""
    assert p[0].all()
    u=j.blank(n,p.shape[1])
    u[0]=I[p[0]] if seed is None else seed
    d=len(p)-1
    v=sq(u[:(n+1)//2])
    for k in range(1,n):
        lo=max(0,(k-d+1)//2)
        hi=k//2+1
        g=p[k-2*(hi-1):k-2*lo+1:2]
        u[k]=np.bitwise_xor.reduce(mul(g,v[lo:hi][::-1]),axis=0)
        if k<len(v):v[k]=sq(u[k])
    return u

def loci(z):
    """Parse only the first half of each remaining suffix for a pivot.
    This works with either pending low data or an as yet unpeeled jump."""
    n=len(z)//2
    deg=np.zeros(z.shape[1],np.int32)
    edges=[]
    for i in range(n):
        ix=np.flatnonzero(deg==i)
        if not len(ix):continue
        for g,sub in j.groups(j.first(z[2*i:n+i,ix])):
            h=g+1
            if h+i>n:continue
            sel=ix[sub]
            deg[sel]=i+h
            edges.append((i,h,sel))
    return deg,edges

def local(z,back=False):
    """g ---> 0^(h-1), f, g_next. Each step inverts the entire unit."""
    u=z.copy()
    if back:
        _,edges=loci(u)
        for i,h,ix in reversed(edges):
            begin=2*i+h-1
            u[begin:,ix]=unit_inverse(u[begin:,ix],len(z)-begin)
        return u
    n=len(z)//2
    deg=np.zeros(z.shape[1],np.int32)
    for i in range(n):
        ix=np.flatnonzero(deg==i)
        if not len(ix):continue
        for g,sub in j.groups(j.first(u[2*i:n+i,ix])):
            h=g+1
            if h+i>n:continue
            sel=ix[sub]
            begin=2*i+g
            u[begin:,sel]=unit_inverse(u[begin:,sel],len(z)-begin)
            deg[sel]=i+h
    return u

def step(d,q,f):
    h=len(f)-1
    if not len(q):
        return f.copy(),j.sh(d,h-1)
    if h==1:
        a=j.blank(len(d)+1,d.shape[1])
        a[:-1]=mul(d,f[0])
        a[1:]^=mul(d,f[1])
        a[2:]^=q
        return a,d
    a=j.prod(d,f)
    a[h+1:]^=q
    return a,j.sh(d,h-1)

def fold(z,top=False):
    """Read the quotient records. Append rows once in increasing order.
    If requested, also form the off-diagonal continuant V."""
    deg,edges=loci(z)
    state=np.vstack((j.homogeneous(z.shape[1]),z))
    if top:
        assert (deg==len(z)//2).all()
        v=j.blank(len(z),z.shape[1])
    for i,h,ix in edges:
        d,q,_=j.ag.decode(state[:2*i+1,ix],i)
        f=z[2*i+h-1:2*i+2*h,ix]
        a,b=step(d,q,f)
        state[:2*(i+h)+1,ix]=j.ag.encode(a,b,a[:0])
        if top:
            if not i:
                v[h-1,ix]=1
            else:
                x,y=v[:i,ix],v[i:2*i-1,ix]
                x1=j.prod(f,x) if i>1 or h>1 else f.copy()
                if len(y):x1[h+1:]^=y
                v[:2*(i+h)-1,ix]=np.vstack((x1,j.sh(x,h-1)))
    if top:
        a,b,_=j.ag.decode(state,len(z)//2)
        return a,b,v[:len(z)//2]
    return state,deg

def peel(state,degree,stop=0):
    """Unfold all or part of the two supplied rows, with no f input."""
    out=state.copy()
    lev=degree.copy()
    for i in range((len(state)-1)//2,stop,-1):
        ids=np.flatnonzero(lev==i)
        if not len(ids):continue
        a,b,_=j.ag.decode(out[:2*i+1,ids],i)
        for g,sub in j.groups(j.first(b)):
            h=g+1;ix=ids[sub]
            assert i-h>=stop
            d=b[g:,sub]
            w=a[:,sub]
            if h==i:
                f=w
                q=d[:0]
            else:
                f=j.ag.solve(w,d,h+1)
                q=(w^j.prod(d,f))[h+1:]
            out[:2*i+1,ix]=j.ag.encode(d,q,j.sh(f,g))
            lev[ix]=i-h
    assert (lev==stop).all()
    return out

def prod_low(u,v,n):
    if n<=0 or not len(u) or not len(v):return j.blank(n,u.shape[1])
    return j.cut(j.prod(u[:n],v[:n]),n)

def square_poly(f):
    a=j.blank(2*len(f)-1,f.shape[1])
    a[::2]=sq(f)
    return a

def middle(a,b,base,n):
    ans=j.blank(n,b.shape[1])
    for k in range(base,base+n):
        j0=max(0,k+1-len(a))
        j1=min(len(b),k+1)
        if j0<j1:
            ans[k-base]=np.bitwise_xor.reduce(mul(a[k+1-j1:k+1-j0][::-1],b[j0:j1]),axis=0)
    return ans

def offset(a,v,base,n,seed=None):
    # Fresh [V/F], no past moments. In case of a jump the full solve is enough.
    t=len(v);r=n//2
    if base==2*t and inv_M(2*(t+r),t)+t+2*r-1>inv_M(t+r,t)+2*t+2*(t+r-1):
        w=sq(unit_inverse(a,t+r,seed));num=j.prod(a,v)
        ans=j.blank(n,a.shape[1])
        for h in range(2):ans[h::2]=middle(w,num[h::2],t,r)
        return ans
    return middle(unit_inverse(a,base+n,seed),v,base,n)

def mobius(a,b,v,y,pending,back,seed=None):
    """y holds unconsumed g_i prefix, then T. Only the latter is changed."""
    L=len(y);t=len(b)
    if not t:return y.copy()
    d=square_poly(a)
    k=prod_low(a,b,L-2)
    shift=offset(a,v,2*t+pending,L-pending,seed)
    if back:
        den=j.cut(d,L).copy()
        den[2:]^=prod_low(k,y,L-2)
        x=j.ag.solve(y,den,L)
        u=y.copy()
        u[pending:]=x[pending:]^shift
        return u
    x=y.copy()
    if pending:
        assert not y[:pending//2].any()
        x[:pending]=j.ag.solve(y[:pending],d,pending)
    x[pending:]^=shift
    den=j.blank(L,y.shape[1]);den[0]=1
    den[2:]=prod_low(k,x,L-2)
    num=prod_low(d,x,L)
    w=j.ag.solve(num,den,L)
    if pending:j.eq(w[:pending],y[:pending])
    return w

def route(z,plan,back,stats):
    if isinstance(plan,int):
        assert len(z)==2*plan
        return local(z,back)
    left,right,kind=plan
    t=extent(left)
    p=z.copy()
    if not back:p[:2*t]=route(p[:2*t],left,False,stats)
    deg,_=loci(p[:2*t])
    for i,ix in j.groups(deg):
        pending=2*(t-i)
        old=p[:2*i,ix]
        y=p[2*i:,ix]
        if not back:
            stats['joins']+=y.shape[1]
            stats['cross_or_stop']+=int(i<t)*y.shape[1]
            stats['no_left_pivot']+=int(i==0)*y.shape[1]
            stats['mobius']+=int(i>0)*y.shape[1]
        def child(x):
            return local(x,back) if pending else route(x,right,back,stats)
        if back:y=child(y)
        if i:
            a,b,v=fold(old,True)
            if kind=="C" and not pending:
                y=finite(a,b,v,y,back)
            else:y=mobius(a,b,v,y,pending,back)
        if not back:y=child(y)
        p[2*i:,ix]=y
    if back:p[:2*t]=route(p[:2*t],left,True,None)
    return p

def extent(plan):
    return plan if isinstance(plan,int) else extent(plan[0])+extent(plan[1])

def terminal(rec):
    z,deg=fold(rec)
    for i,ix in j.groups(deg):assert not z[1+2*i:,ix].any()
    return j.ag.unscale(z)

def unterminal(y):
    deg=j.degree_code(y[1:])
    z=peel(j.ag.unscale(y,True),deg)
    assert (z[0]==1).all()
    return z[1:],deg

def finite(a,b,v,y,back):
    # Finite polynomials P,Q give the same projection as the X variant.
    t=len(b);n=len(y)
    w=middle(unit_inverse(a,2*t),v,t-1,t+1)
    p=middle(a,w[1:],t,t)
    q=middle(w,b,t-1,t+1)
    head,den=(q,a) if back else (a,q)
    s=prod_low(head,y,n)^j.cut(p,n)
    d=j.cut(den,n).copy()
    d[2:]^=prod_low(b,y,n-2)
    return j.ag.solve(s,d,n)

def switch(a,b,v,y,kind,back):
    if kind=='C':return finite(a,b,v,y,back)
    assert kind=='X'
    return mobius(a,b,v,y,0,back)

# Additional ordinary-only implementation. One sweep for all matrices at
# the same local origin. Inverse snapshots are taken during row peeling.
def spine(plan):
    stages=[]
    while not isinstance(plan,int):
        l,r,kind=plan
        stages.append((extent(l),r,kind))
        plan=l
    return plan,stages[::-1]

def sweep(z,lo,hi,ab,vw):
    for k in range(lo,hi):
        f=z[2*k:2*k+2]
        assert f[0].all()
        if ab is not None:ab=step(*ab,f)
        if vw is not None:
            if k:vw=step(*vw,f)
            else:vw=(j.homogeneous(z.shape[1]),z[:0])
    return ab,vw

def start(z):
    return j.homogeneous(z.shape[1]),z[:0]

def shared_in(z,plan,top=True):
    n,stages=spine(plan)
    f=z.copy()
    f[:2*n]=local(f[:2*n])
    cur=0;ab=start(z);vw=()
    for t,child,kind in stages:
        ab,vw=sweep(f,cur,t,ab,vw)
        end=2*(t+extent(child))
        inp=switch(*ab,vw[0],f[2*t:end],kind,False)
        f[2*t:end]=shared_in(inp,child,False)
        cur=t
    if not top:return f
    ab,_=sweep(f,cur,extent(plan),ab,None)
    return j.ag.encode(*ab,z[:0])

def single_peel(a,b,inv=None):
    if len(b)==1:
        return b,b[:0],a
    inv=I[b[0]] if inv is None else inv
    f0=mul(a[0],inv)
    f=np.stack((f0,mul(a[1]^mul(b[1],f0),inv)))
    if len(b)==2:q=j.homogeneous(a.shape[1])
    else:
        q=a[2:]^mul(b[1:],f[1])
        q[:-1]^=mul(b[2:],f[0])
    return b,q,f

def shared_out(z,plan,top=True):
    n,stages=spine(plan)
    cache={}
    if top:
        m=extent(plan)
        cuts={t for t,_,_ in stages}
        a,b,_=j.ag.decode(z,m)
        f=j.blank(2*m,z.shape[1])
        for k in range(m,0,-1):
            if k in cuts:cache[k]=(a,b)
            a,b,w=single_peel(a,b)
            f[2*k-2:2*k]=w
    else:f=z.copy()
    mat={}
    cur=0;ab=None if top else start(z);vw=()
    for t,_,_ in stages:
        ab,vw=sweep(f,cur,t,ab,vw)
        mat[t]=(*(cache[t] if top else ab),vw[0])
        cur=t
    for t,child,kind in reversed(stages):
        end=2*(t+extent(child))
        seg=shared_out(f[2*t:end],child,False)
        f[2*t:end]=switch(*mat[t],seg,kind,True)
    f[:2*n]=local(f[:2*n],True)
    return f

# The separate fixed-cut experiment receives only d,q,T and its packet.
def fixed_in(a,b,T,packet):
    j.eq(mul(a[0],packet),j.homogeneous(a.shape[1])[0])
    f=j.blank(14,T.shape[1])
    d,q=a,b
    for k in range(7,0,-1):
        d,q,w=single_peel(d,q)
        f[2*k-2:2*k]=w
    _,vw=sweep(f,0,7,None,())
    u=local(mobius(a,b,vw[0],T,0,False,packet))
    d,q=step(a,b,u[:2])
    d,q=step(d,q,u[2:])
    return d,q,I[d[0]]

def fixed_out(d,q,packet):
    j.eq(mul(d[0],packet),j.homogeneous(d.shape[1])[0])
    w,e,f9=single_peel(d,q)
    u=I[e[0]]
    a,b,f8=single_peel(w,e,u)
    x=local(np.vstack((f8,f9)),True)
    f=j.blank(14,d.shape[1])
    w,e=a,b
    for k in range(7,0,-1):
        w,e,p=single_peel(w,e)
        f[2*k-2:2*k]=p
    _,vw=sweep(f,0,7,None,())
    return a,b,mobius(a,b,vw[0],x,0,True,u),u

def wires(k):
    d,b,y=[0],[],list(range(1,71))
    for _ in range(k):
        d,b,y=y[:2]+b,d,y[2:]
    return d+b

def cut_run(raw,c,back,prefix=False):
    # Physical word layout on both endpoints. No trusted data replace an
    # inactive word, even if a word happens to be zero there.
    z=raw.copy()
    if not c.any():return z
    p=raw[71,c]
    if back:
        block=raw[wires(9)][:,c]
        if prefix:
            z[:19,c]=np.vstack((j.homogeneous(block.shape[1]),shared_out(j.ag.encode(
                block[:10],block[10:],block[:0]),(5,4,'X'))))
            z[71,c]=0
        else:
            a,b,t,u=fixed_out(block[:10],block[10:],p)
            z[np.ix_(wires(7),c)]=np.vstack((a,b))
            z[15:19,c]=t
            z[71,c]=u
    else:
        if prefix:
            block=shared_in(raw[1:19,c],(5,4,'X'))
            d,q,_=j.ag.decode(block,9)
            # This prefix closes its packet.
            v=0
        else:
            block=raw[wires(7)][:,c]
            d,q,v=fixed_in(block[:8],block[8:],raw[15:19,c],p)
        z[np.ix_(wires(9),c)]=np.vstack((d,q))
        z[71,c]=v
    return z

def harness(v,c,a,b,t,d,q,hashes):
    raw=np.vstack((j.homogeneous(len(c)),v['S'],j.blank(1,len(c))))
    ideal=raw.copy()
    ideal[np.ix_(wires(9),c)]=np.vstack((d,q))
    fixed=raw.copy()
    fixed[np.ix_(wires(7),c)]=np.vstack((a,b))
    j.eq(fixed[15:19,c],t)
    fixed[71,c]=I[a[0]]
    out=cut_run(fixed,c,False)
    ideal[71,c]=I[d[0]]
    j.eq(out,ideal)
    j.eq(cut_run(out,c,True),fixed)
    j.eq(out[:,~c],raw[:,~c])
    hashes['fixed'].update(j.canonical_bytes(out))
    test=cut_run(raw,c,False,True)
    ideal[71,c]=0
    j.eq(test,ideal)
    j.eq(cut_run(test,c,True,True),raw)
    hashes['prefix'].update(j.canonical_bytes(test[:71]))
    return int(c.sum()),len(c)-int(c.sum()),int((a[-1]==0).sum())

def test_cohort(tag,plan,more,quick=False):
    expected=j.rec5('raw35')['VERIFIED']['cohorts'][tag]
    hs=j.Hs('input','final_DQ_sha','gauge_normal','records','fixed','prefix','shared_outputs')
    stats=Counter()
    for pos,v,c,A,B,T,D,Q in j.batches7(tag,size=6144):
        S=v['S']
        if quick and pos>0:break
        count,off,low=harness(v,c,A,B,T,D,Q,hs)
        stats.update(rows=S.shape[1],active9=count,bypass9=off,low7=low)
        rec=route(S,plan,False,stats)
        # Comparison only, never provided to route(), terminal() or their inverses.
        degree,edges=loci(rec)
        for i,h,ix in edges:
            stats['unit' if h==1 else 'jump']+=len(ix)
            stats['max_h']=max(h,stats['max_h'])
        valid=np.arange(35)[:,None]<v['level']
        j.eq(rec.reshape(35,2,-1).transpose(0,2,1)[valid],v['f'].transpose(0,2,1)[valid])
        stats['checked_quotients']+=int(valid.sum())
        y=terminal(rec)
        back,deg=unterminal(y)
        j.eq(deg,degree);j.eq(back,rec)
        g=route(back,plan,True,None)
        j.eq(g,S)
        for name,val in [('input',g),('final_DQ_sha',y[1:]),('gauge_normal',y),('records',rec)]:
            hs[name].update(j.canonical_bytes(val))
        full=v['level']==35
        stats['ordinary35']+=int(full.sum())
        if full.any():
            for kind,p in (('shared',plan),('finite',more)):
                z=shared_in(S[:,full],p)
                j.eq(j.ag.unscale(z),y[:,full])
                rebuilt=shared_out(z,p)
                j.eq(rebuilt,S[:,full])
                if kind=='shared':hs['shared_outputs'].update(j.canonical_bytes(z))
    hashes=j.hexes(hs)
    if not quick or tag!='weighted':
        for name in ('input','final_DQ_sha','gauge_normal'):
            assert hashes[name]==expected[name],(tag,name,hashes[name])
        assert stats['unit']==expected['stats']['jump_1']
        assert stats['jump']==sum(c for key,c in expected['stats'].items() if key.startswith('jump_') and key!='jump_1')
        assert stats['rows']==expected['rows']
    print('VERIFIED',tag,dict(stats),flush=True)
    return dict(counts=dict(stats),sha256=hashes)

def accounting(n,mode='top',price=69,kinds='XC',lock=0):
    val,plan=optimum(n,price,mode,lock,kinds)
    logs=[]
    def visit(p,m,start=0):
        if isinstance(p,int):
            cost=sum(inv_M(2*i) for i in range(1,p+1))
            logs.append(dict(action='local',origin=start,n=p,fw_M=cost,bw_M=cost,fw_I=p,bw_I=p))
            return
        left,right,kind=p
        t=extent(left);r=extent(right)
        lm,rm=children(m)
        assert kind!='step'
        visit(left,lm,start)
        mat=pair_price(t,m)
        off,fw,bw=quote(t,r)[kind]
        logs.append(dict(action=kind,origin=start,t=t,r=r,sweep=m,
                         matrices_each_M=mat,offset_each_M=off,transform_fw_M=fw,transform_bw_M=bw,
                         fw_M=mat+off+fw,bw_M=mat+off+bw,fw_I=1,bw_I=1))
        visit(right,rm,start+t)
    visit(plan,mode)
    logs.append(dict(action='outer_rows',fw_M=fold_M(n),bw_M=peel_M(n),fw_I=0,bw_I=n-1))
    agg={k:sum(item[k] for item in logs) for k in ('fw_M','bw_M','fw_I','bw_I')}
    charged=42*(agg['fw_M']+agg['bw_M'])+price*(agg['fw_I']+agg['bw_I'])
    assert charged==val+42*(fold_M(n)+peel_M(n))+price*(n-1)
    return dict(plan=plan,charges=logs,**agg,M=agg['fw_M']+agg['bw_M'],I=agg['fw_I']+agg['bw_I'],
                I_tariff=price,model_both_T=charged)

def fixed_bill():
    # The input packet can seed delta on the forward map. The last reverse
    # row peel gives the new packet and seeds delta in the other direction.
    off,fw,bw=quote(7,2)['X']
    folds=fold_M(6)
    leaves=inv_M(4)+inv_M(2)
    a=peel_M(7)+folds+off+fw+leaves+fold_M(9)-fold_M(7)
    b=peel_M(9)+folds+off+bw+leaves
    u=6+2+1;v=8+2
    total=42*(a+b)+69*(u+v)
    return dict(applies_to='internal 7-9 with the reciprocal packet',peel7_M=peel_M(7),
                V_M=folds,offset_M=off,transform_M=[fw,bw],reciprocal_leaves_M=leaves,
                append_rows_M=fold_M(9)-fold_M(7),peel9_M=peel_M(9),fw_M=a,bw_M=b,
                fw_I=u,bw_I=v,model_both_T=total,excess_over_6120_T=total-6120)

def ledger():
    a=accounting(35)
    prior=j.rec6('budget')['PROJECTED']
    room=j.room6(285);joint=room+j.S3
    assert abs(joint-prior['regular_core_subtotal_T']-113316.4250819399)<1e-6
    assert prior['regular_core_subtotal_T']==145434
    norm=prior['normalization_T']
    add=prior['separate_exit_min_T']
    assert (norm,add)==(6084,654)
    def assess(m):
        return dict(model_before_unpriced_T=m,room_including_S3_replacement_T=joint-m,
                    room_with_legacy_S3_only_T=room-m,
                    room_with_legacy_S3_norm_and_exit_min_T=room-m-norm-add,
                    conditional_B_legacy_norm_exit_min=j.score6(m+norm+add))
    pfx=accounting(9)
    others={k:accounting(35,*args) for k,args in [
        ('plain',('plain',)),('finite',('top',69,'C')),('first_nine_single_block',('top',69,'XC',9)),
        ('free_I',('top',0)),('make_and_clear',('top',108))]}
    profiles={}
    for k,obj in others.items():
        profiles[k]={t:u for t,u in obj.items() if t!='charges'}
        profiles[k]['projected_ledgers']=assess(obj['model_both_T'])
    floor={}
    for f in (0,1,2):
        v,plan=relaxed(35,'top',f)
        rows=fold_M(35)+sum(i-1 for i in range(3,36))
        base=42*(v+rows)
        floor[str(f)]=dict(matrix_sweeps_paid=f,terminal_fold_peel_M=rows,other_M=v,
            minimizing_tree=plan,total_M=v+rows,T_at_42=base,room_to_legacy_S3_only_T=room-base,
            room_including_S3_replacement_T=joint-base)
    assert floor['1']['room_to_legacy_S3_only_T']<0
    assert a['model_both_T']==213804 and pfx['model_both_T']==22050
    assert a['plan']==((((6,3,'X'),4,'X'),6,'X'),((5,3,'X'),8,'X'),'X')
    cuts=[t for t,_,_ in spine(a['plan'])[1]]
    assert cuts==[6,9,13,19]
    slots=70+sum(3*t+1 for t in cuts)
    outcomes=dict(Q_assumed_for_budget=889,baseline_B=306.231705418,legacy_Chien_T=j.COST,
        legacy_S3_T=j.S3,room_at_285_without_Chien_T=joint,room_at_285_with_legacy_S3_T=room,
        old_core_removed_once_T=145434,old_exchange_floor_carried_T=0,
        old_pivots_carried_T=0,isolated_packet_harness_carried_T=0,
        extra_legacy_normalization_T=norm,extra_separate_exit_min_T=add,
        selected=assess(a['model_both_T']),alternate_prices=profiles)
    pfx['gap_vs_20346_T']=pfx['model_both_T']-20346
    pfx['unmerged_same_width']=accounting(9,'plain')['model_both_T']
    return dict(scope='Ordinary path. Field operations, independent linear layers free. Scalar inverse sensitivity, not gate counts.',
        fixed_cut=fixed_bill(),closed_prefix=pfx,regular35=a,budget=outcomes,
        floors_by_matrix_sweeps=floor,
        floor_scope='Formal separate bilinear modules, no scalar inverse charges, no cross-module product sharing other than the stated snapshots.',
        explicit_inverse_snapshot_field_slots=slots,root_cuts=cuts,available_spare_field_words=2,
        complete_T=None,complete_Q=None,HMR=None,gate_T=None,new_score=None,net_saving=None,build=False)

def write(name,obj):
    file=HERE/name
    doc=json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n'
    file.write_text(doc,encoding='utf-8')
    assert file.read_text(encoding='utf-8')==doc

def main():
    p=ledger()
    a=p['regular35']
    alt=p['budget']['alternate_prices']['finite']
    print('MODEL',p['fixed_cut'],p['closed_prefix'],p['budget']['selected'],flush=True)
    stats={}
    for tag in ('directed','historical','weighted'):
        stats[tag]=test_cohort(tag,a['plan'],alt['plan'])
    def count(k):return sum(u['counts'].get(k,0) for u in stats.values())
    assert (count('rows'),count('active9'),count('bypass9'),count('low7'))==(103078,102209,869,28)
    assert stats['weighted']['counts']['jump']==731
    core=dict(rows=count('rows'),fixed_and_prefix_active=count('active9'),
        fixed_and_prefix_bypass=count('bypass9'),active_A7zero=count('low7'),
        all_unit_steps=count('unit'),all_nonunit_steps=count('jump'),all_mobius=count('mobius'),
        all_pending_or_stopped=count('cross_or_stop'),checked_quotients=count('checked_quotients'),
        shared_full_degree_cases_per_plan=count('ordinary35'),
        forward_errors=0,inverse_errors=0,bypass_errors=0,reference_hash_errors=0,
        gate_T=None,HMR=None,Q=None)
    scope='DQI GF(4096). Fixed 7→9 and closed 0→9 under supplied flag. Local series to quotient records through 35. Algebra only.'
    v=dict(scope=scope,summary=core,full_plan=a['plan'],additional_regular_plan=alt['plan'],
           all_cohorts='Word endpoints through normalized D,Q. Includes jumps. Compared separately to raw35 terminal hashes.',
           extra_runs='The two shared-matrix schedules are run separately on the entire level-35 subset. Other cases use local recomputation.',
           cohorts=stats)
    missing=['Wire schedule with two free field words, controls, cleanup, HMR signs and phases.',
             'Pricing of degree routing, jumps and stops. Inverse selection from genuine output only.',
             'Normalization, the actual converter to Chien, global Q and end-to-end gates.']
    h=dict(track='astra_route',scope=scope,verified=core,
        projected=dict(model_7_to_9_T=p['fixed_cut']['model_both_T'],model_closed_0_to_9_T=p['closed_prefix']['model_both_T'],
            regular35_T=a['model_both_T'],ordinary_M=a['M'],ordinary_I=a['I'],
            room_including_S3_replacement_T=p['budget']['selected']['room_including_S3_replacement_T'],
            separate_one_matrix_sweep_floor_T=p['floors_by_matrix_sweeps']['1']['T_at_42'],
            complete_T=None,complete_Q=None,HMR=None,new_score=None,build=False,net_saving=None),
        missing=missing,build=False,net_saving=None)
    p['missing']=missing
    write('receipt.json',dict(VERIFIED=v,PROJECTED=p))
    write('handoff.json',h)
    print('VERIFIED',core,flush=True)
    print('PROJECTED',h['projected'],flush=True)

if __name__=='__main__':
    main()

