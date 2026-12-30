# SPDX-License-Identifier: Apache-2.0
r"""Isolated RS tail. All array slices group columns classically, never a gate count.
Reproduce under the mandated environment with python -I -B ..\guard.py check.py.
"""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import eight as j
from collections import Counter
import hashlib, json
from functools import lru_cache

ROOT=Path(__file__).resolve().parent
np,mul,prod,I,eq,zeros=j.np,j.mul,j.prod,j.I,j.eq,j.blank
cat=np.concatenate
one=j.homogeneous
F=[j.poly(j.p.pad(i)) for i in range(36)]
VIRTUAL=dict(gates=None,gate_T=None,HMR=None,phase=None,Q=None,global_Q=None)
SLOTS=[([0],[])]
for i in range(35):
    a,b=SLOTS[-1]
    SLOTS.append(([2*i+1,2*i+2]+b,a))

def inv(a,n,packet):
    # J=a*J^2. The lower half is already available, only two parity slices are new.
    if n==1:return packet[None,:]
    s=(n+1)//2
    b=inv(a,s,packet)
    v=zeros(n,a.shape[1])
    v[:s]=b
    z=j.sq(b)
    for k in range(s,n):
        lo=max(0,(k-len(a)+2)//2)
        v[k]=np.bitwise_xor.reduce(mul(a[k-2*lo::-2],z[lo:k//2+1]),axis=0)
    return v

def high(a,v,start,n,packet):
    assert start%2==n%2==0 and len(v)+1==len(a)
    h=(start+n)//2
    J=inv(a,h,packet)
    l=prod(a,v)
    u=zeros(n,a.shape[1])
    z=j.sq(J)
    for i in range(0,n,2):
        k=(start+i)//2
        stop=min(len(v),k+1)
        u[i]=np.bitwise_xor.reduce(mul(l[:2*stop:2],z[k::-1][:stop]),axis=0)
        u[i+1]=np.bitwise_xor.reduce(mul(l[1:2*stop:2],z[k::-1][:stop]),axis=0)
    return u,J

def paired(e,c,checkpoint=0,save=False):
    # All records have even length. The denominator cannot change between these two clocks.
    n,N=e.shape
    rec=zeros(n,N)
    z=np.zeros(N,np.int32);p=z.copy()
    audit=None
    for i in range(0,n,2):
        if i==checkpoint and i:
            z0,p0=controller(rec[:i])
            eq(z,z0);eq(p,p0)
            dividing=p0>0
            den=np.where(dividing,e,c)
            num=np.where(dividing,c,e)
            assert den[0].all()
            r=j.ag.solve(num,den,n-i)
            if save:audit=(e.copy(),c.copy(),r.copy(),z0.copy(),p0.copy())
            u=zeros(n-i,N);u[0]=1
            e=np.where(dividing,u,r);c=np.where(dividing,r,u)
            z,p=z0,p0
        delay=(p==0)&(e[0]==0)
        two=delay&(e[1]==0)
        assert not ((e[0]==0)&(p!=0)).any() and c[0,p==0].all()
        a=I[np.where(delay,e[1],e[0])]
        l=mul(c[0],a)
        b=np.where(delay,0,mul(c[1]^mul(l,e[1]),a))
        rec[i]=np.where(delay,0,l)
        rec[i+1]=np.where(delay,l,b)
        z,p=tickword(z,p,rec[i])
        assert (p[~delay]>0).all()
        z,p=tickword(z,p,rec[i+1])
        commit=(~delay)&(p==0)
        ea=np.where(two,e[2:],np.where(delay,e[1:-1],e[:-2]))
        ca=np.where(two,c[:-2],np.where(delay,c[1:-1],c[2:]))
        ca^=mul(l,e[2:])^mul(b,e[1:-1])
        e,c=np.where(commit,ca,ea),np.where(commit,ea,ca)
    assert not p.any() and not (z%2).any()
    return rec,audit

def shifted(a,by,n):
    ii=np.arange(n)[:,None]-by
    ok=(ii>=0)&(ii<len(a))
    return np.where(ok,np.take_along_axis(a,np.clip(ii,0,len(a)-1),axis=0),0)

def bezout_half(E,O):
    # Fixed degree clock: one positive power of each quotient per slot.
    # Its constant coefficient is merged into the last slot of that same quotient.
    assert O[-1].all() and len(O)==len(E)==18
    a=O
    b=(E^mul(O,mul(E[-1],I[O[-1]])))[:-1]
    n=E.shape[1]
    u=zeros(17,n);v=zeros(17,n);v[0]=1
    skip=np.zeros(n,bool)
    for i in range(17,1,-1):
        t=j.degree(b)
        assert (t>=0).all() and (t<i).all()
        skip|=t<i-1
        by=i-1-t
        final=by==0
        live=t!=0
        # Coefficients and gathers on non-selected lanes are straight-line placeholders.
        align=shifted(b,by,i)
        z=I[align[-1]]
        hi=np.where(live,mul(a[i],z),0)
        lo=np.where(final,mul(a[i-1]^mul(hi,align[-2]),z),0)
        a1=a[:i]^mul(align,lo)
        a1[1:]^=mul(align[:-1],hi)
        p=18-i
        assert not v[p:,live].any()
        delta=zeros(p+1,n)
        delta[:p]=mul(v[:p],lo)
        delta[1:]^=mul(v[:p],hi)
        u1=u^shifted(delta,by,17)
        a,b=np.where(final,b,a1),np.where(final,a1[:-1],b[:-1])
        u,v=np.where(final,v,u1),np.where(final,u1,v)
    assert len(b)==1 and b[0].all()
    return mul(v,I[b[0]]),skip


def times(f,a,b):
    # On a linear quotient, the next row is f*a+z^2*b.
    out=zeros(len(a)+1,a.shape[1])
    out[:-1]=mul(f[0],a)
    out[1:]^=mul(f[1],a)
    if len(b):out[2:]^=b
    return out

def peel(a,b):
    # Non-normalized step back at a unit pivot. Also works on two padded rows.
    assert b[0].all() and len(a)==len(b)+1 and len(b)>=2
    v=I[b[0]]
    L=mul(a[0],v)
    H=mul(a[1]^mul(L,b[1]),v)
    rem=a[2:]^mul(H,b[1:])
    if len(b)>2:rem[:-1]^=mul(L,b[2:])
    return np.stack((L,H)),rem

def second(a,b):
    # Prefix transpose with f1 deliberately discarded. No externally supplied V or H.
    fs=[]
    while len(b)>=2:
        f,r=peel(a,b)
        fs.append(f)
        a,b=b,r
    assert (b==1).all()
    v=fs.pop()
    h=one(a.shape[1])
    while fs:
        v,h=times(fs.pop(),v,h),v
    return v,h

def residual(a,b,t,packet):
    v,h=second(a,b)
    m,n=len(b),len(t)
    off,J=high(a,v,2*m,n,packet)
    assert len(J)>=n
    x=t^off
    e=prod(a[:n],x)[:n]
    c=J[:n].copy()
    c[2:]^=prod(b[:n-2],x[:n-2])[:n-2]
    return v,h,e,c,off

def tickword(zeros_seen,pending,x):
    idle=pending==0
    scan=idle&(x==0)
    return (np.where(scan,zeros_seen+1,0),
            np.where(scan,0,np.where(idle,zeros_seen+1,pending-1)))

def controller(rec):
    z=np.zeros(rec.shape[1],np.int32)
    p=z.copy()
    for x in rec:z,p=tickword(z,p,x)
    return z,p

def clocks(e,c,checkpoint=0,save=False):
    # Exactly n serial clocks, one word removed from each current series each time.
    # No special loop exit for an all-zero e. Lower n is a public clock, not a lane.
    n,N=e.shape
    rec=zeros(n,N)
    z=np.zeros(N,np.int32)
    p=z.copy()
    audit=None
    for i in range(n):
        if i==checkpoint and i:
            z0,p0=controller(rec[:i])
            eq(z,z0);eq(p,p0)
            dividing=p0>0
            den=np.where(dividing,e,c)
            num=np.where(dividing,c,e)
            assert den[0].all()
            r=j.ag.solve(num,den,n-i)
            if save:
                audit=(e.copy(),c.copy(),r.copy(),z0.copy(),p0.copy())
            u=zeros(n-i,N);u[0]=1
            e=np.where(dividing,u,r)
            c=np.where(dividing,r,u)
            z,p=z0,p0
        delay=(p==0)&(e[0]==0)
        assert not ((e[0]==0)&(p!=0)).any()
        assert c[0,p==0].all()
        # I[0]=0. When delaying the multiplication is masked, both slices still shrink.
        x=mul(c[0],I[e[0]])
        rec[i]=x
        last=(p==1)
        w=c[1:]^mul(e[1:],x)
        e,c=np.where(delay,e[1:],np.where(last,w,e[:-1])),np.where(
            delay,c[:-1],np.where(last,e[:-1],w))
        z,p=tickword(z,p,x)
    assert not p.any() and not (z%2).any()
    return rec,audit

def read_records(rec):
    # Parse possible record starts in a fixed order. Only the record enters.
    r=len(rec)//2
    at=np.zeros(rec.shape[1],np.int32)
    steps=[]
    for i in range(r):
        ids=np.flatnonzero(at==i)
        if not len(ids):continue
        far=j.first(rec[2*i:2*i+r-i,ids])
        for h0,sel in j.groups(far):
            if h0==r-i:
                assert not rec[2*i:,ids[sel]].any()
                continue
            h=h0+1
            ix=ids[sel]
            f=rec[2*i+h-1:2*(i+h),ix]
            assert f[0].all()
            steps.append((i,h,ix,f))
            at[ix]=i+h
    return at,steps

def suffix(rec,m):
    # Right residues in X order. Skipped degrees become a common factor, not holes.
    r=len(rec)//2
    assert m+r==35
    k,steps=read_records(rec)
    u=zeros(r+1,len(k));w=zeros(r,len(k))
    for t,sel in j.groups(k):
        u[:r-t+1,sel]=F[m+t]
    counts=Counter()
    for i,h,ix,f in reversed(steps):
        old=u[:r-i-h+1,ix]
        add=prod(f[::-1],old)
        if r-i-h:add[:r-i-h]^=w[:r-i-h,ix]
        u[:r-i+1,ix]=add
        w[:r-i,ix]=j.cut(old,r-i)
        counts[str(h)]+=len(ix)
    return u[::-1],w[::-1],m+k,counts

def direct(a,b,v,h,u,w):
    # Final D,N in descending X powers (same array order as z).
    d=prod(a,u);d[2:]^=prod(b,w)
    n=prod(v,u);n[2:]^=prod(h,w)
    return d,n

def zipper(a,b,u,w):
    # At every boundary the left and right pairs together have 72 field positions.
    while len(b)>=2:
        assert len(a)+len(b)+len(u)+len(w)==72
        f,rem=peel(a,b)
        a,b=b,rem
        u,w=times(f,u,w),u
    assert (b==1).all()
    return times(a,u,w),u

def unzip(d,n,m):
    # Exact inverse even on early stops: do NOT remove F or request k.
    a=one(d.shape[1]);b=a[:0]
    for i in range(m):
        assert len(a)+len(b)+len(d)+len(n)==72
        f,rem=peel(d,n)
        d,n=n,rem
        a,b=times(f,a,b),a
    return a,b,d,n



def carrier(d,n):
    # d,n are descending X. D=E(X^2)+X O(X^2), N=N0(X^2)+X N1(X^2).
    # All polynomials after splitting are ascending in X^2.
    E,O=d[::-1][::2],d[::-1][1::2]
    R,skip=bezout_half(E,O)
    if E.shape[1]<20:
        a0=j.divide_one(prod(E,R),O)[1]
        assert (a0[0]==1).all() and not a0[1:].any(),("R",a0[:,0])
    s=j.ag.solve(j.cut(R[::-1],34),O[::-1],34)
    vals=[]
    for i in (0,1):
        a=n[::-1][i::2]
        v=prod(s[:16+len(a)],a[::-1])[len(a)-1:len(a)+16]
        J=prod(O[1:],v[::-1])[16:]
        T=prod(E[1:],v[::-1])[16:]
        if E.shape[1]<20:
            expected=j.divide_one(prod(R,a),O)[1]
            assert np.array_equal(J,expected),("J",J[:,0],expected[:,0])
            temp=prod(E,J)
            temp[:len(a)]^=a
            quotient,rem=j.divide_one(temp,O)
            assert not rem.any(),("rem",rem[:,0])
            if not i:quotient[0]^=mul(n[0],I[O[-1]])
            assert np.array_equal(T,quotient),("T",T[:,0],quotient[:,0])
        vals.append((J,T))
    (j0,t0),(j1,t1)=vals
    k=zeros(35,d.shape[1])
    k[:34:2]=t0
    k[0]^=mul(n[0],I[O[-1]])
    k[2::2]^=j1
    k[1::2]=t1^j0
    return k,skip

def numerator(d,k):
    # Input K ascending X, D descending X. Output N descending X.
    O=d[::-1][1::2]
    f=prod(O,k[::2]);g=prod(O,k[1::2])
    raw=zeros(69,k.shape[1])
    raw[::2]=f;raw[1::2]=g
    # Compact coefficient implementation of rem(D' K, D).
    return j.divide_one(raw,d[::-1])[1][::-1]

def terminal(a,b,t,packet,split=0,diagnose=False):
    m=len(b)
    v,h,e,c,off=residual(a,b,t,packet)
    rec,cut=paired(e,c,split,diagnose)
    u,w,k,cnt=suffix(rec,m)
    d,n=direct(a,b,v,h,u,w)
    if diagnose:
        d0,n0=zipper(a,b,u,w)
        eq(d,d0);eq(n,n0)
    K,skip=carrier(d,n)
    # Everything after the output frame here is for verification only.
    aux=dict(k=k,cnt=cnt,skip=skip,rec=rec,cut=cut,u=u,w=w,n=n,off=off)
    return cat((d[::-1],K)),aux

def unterminal(y,m):
    d=y[35::-1]
    n=numerator(d,y[36:])
    t,_=high(d,n,2*m,70-2*m,I[d[0]])
    a,b,u,w=unzip(d,n,m)
    return a,b,t,I[a[0]],(u,w,n)

def ordinary(a,b,t,packet):
    _,_,e,c,_=residual(a,b,t,packet)
    rec,_=paired(e,c)
    assert rec[::2].all()
    for i in range(0,len(rec),2):
        a,b=times(rec[i:i+2],a,b),a
    return a,b,I[a[0]]

def unordinary(d,q,packet,m):
    # Input only the two actual rows and their reciprocal packet.
    r=len(q)-m
    a,b=d,q
    u=one(d.shape[1]);w=u[:0]
    for _ in range(r):
        f,rem=peel(a,b)
        a,b=b,rem
        u,w=times(f,u,w),u
    v,_=second(a,b)
    packet_a=I[a[0]]
    off,J=high(a,v,2*m,2*r,packet_a)
    invd=inv(d,2*r,packet)
    n=2*r
    x=prod(prod(w,J[:n])[:n],invd)[:n]
    return a,b,off^x,packet_a

def wrap(src,control,pin,A,B,T,endpoint=False):
    z=src.copy()
    rows=control.nonzero()[0]
    if endpoint:
        assert len(A)==71 and B is None
        z[:,rows]=A
    else:
        z[np.ix_(SLOTS[len(B)][0]+SLOTS[len(B)][1],rows)]=cat((A,B))
        if T is not None:
            i=2*len(B)+1
            z[i:i+len(T),rows]=T
    p=np.zeros(len(control),np.int32)
    if pin is not None:p[rows]=pin
    return cat((z,control.astype(np.int32)[None,:],p[None,:]))

def words(frame,m,r):
    hit=frame[71]!=0
    sub=frame[:71,hit]
    return (sub[SLOTS[m][0]],sub[SLOTS[m][1]],sub[2*m+1:2*(m+r)+1],frame[72,hit])

def hashpart(h,x):h.update(j.canonical_bytes(x))
def bitsrank(x):
    basis={}
    for col in (x^x[:,:1]).T.astype('<u2'):
        v=int.from_bytes(col.tobytes(),'little')
        while v:
            t=v.bit_length()
            if t in basis:v^=basis[t]
            else:
                basis[t]=v
                break
    return len(basis)




def new_log(m,r):
    return dict(m=m,r=r,stats=Counter(),counts={name:Counter() for name in j.COHORTS if name!='all'},
                digests=j.Hs('entry','exit','restored'))

def add_log(log,base,end,got,pos):
    eq(base,got)
    eq(base[71],end[71])
    hit=base[71].astype(bool)
    eq(base[:,~hit],end[:,~hit])
    assert not base[72,~hit].any()
    k=log['m']+log['r']
    eq(base[2*k+1:71],end[2*k+1:71])
    for h,x in zip(log['digests'].values(),(base,end,got)):hashpart(h,x)
    log['stats'].update(rows=len(hit),active=j.pop(hit),bypass=j.pop(~hit))
    ids=np.arange(pos,pos+len(hit))
    for label,row in log['counts'].items():
        sl=j.COHORTS[label]
        take=(ids>=sl.start)&(ids<sl.stop)
        row.update(active=j.pop(take&hit),bypass=j.pop(take&~hit))

def finish_log(log):
    assert log['stats']['rows']==103078
    log['digests']=j.hexes(log['digests'])
    assert log['digests']['entry']==log['digests']['restored']
    log['word_errors']=0
    return log

def run_rows(log,pos,v,hit,a,b,t,d,q):
    m,r=log['m'],log['r']
    src=cat((one(len(hit)),v['S']))
    base=wrap(src,hit,I[a[0]],a,b,t)
    ref=wrap(src,hit,I[d[0]],d,q,None)
    if hit.any():
        A,B,T,H=words(base,m,r)
        x,y,p=ordinary(A,B,T,H)
        end=wrap(base[:71],hit,p,x,y,None)
        eq(end,ref)
        D,Q,_,P=words(end,m+r,0)
        ra,rb,rt,rp=unordinary(D,Q,P,m)
        got=wrap(end[:71],hit,rp,ra,rb,rt)
    else:end=base;got=base.copy()
    add_log(log,base,end,got,pos)
    log['stats'].update(z_degree_loss=j.pop(a[-1]==0))

def pilots():
    logs={}
    for m in j.WINDOWS:
        main=new_log(m,4)
        for pos,v,hit,a,b,t,d,q in j.batches8(m):
            run_rows(main,pos,v,hit,a,b,t,d,q)
        logs[f'{m}_{m+4}']=finish_log(main)
        print('VERIFIED',m,'+4',main['stats'],flush=True)
    for m in (25,29):
        r=35-m
        info=new_log(m,r)
        for pos,v in j.batches6():
            hit=v['level']==35
            w=j.subset(v,hit)
            a,b=j.rows6(w,m)
            d,q=j.rows6(w,35)
            run_rows(info,pos,v,hit,a,b,w['S'][2*m:],d,q)
        logs[f'{m}_35']=finish_log(info)
    return logs

def rank_sample(a,b,t,packet,k,aux):
    e,c,r,_,_=aux['cut']
    base=cat((a,b,packet[None,:]))
    rec=aux['rec']
    v,h=second(a,b)
    sets={
        'input':(base,t),
        'input_with_offset':(base,t,aux['off']),
        'uncompressed_29':(base,rec[:8],e,c),
        'ratio_29':(base,rec[:8],r),
        'padded_pair':(base,aux['u'],aux['w']),
        'both_columns_and_padded_pair':(base,v,h,aux['u'],aux['w']),
    }
    return {key:cat(z)[:,k] for key,z in sets.items()}

def evidence(parts):
    out={}
    for key in parts[0]:
        x=cat([a[key] for a in parts],axis=1)[:,:2048]
        assert x.shape[1]==2048
        rank=bitsrank(x)
        out[key]=dict(words=len(x),affine_binary_rank=rank,over_889=max(0,rank-889),
                      sha256=j.sha(j.canonical_bytes(x)))
    assert out['uncompressed_29']['affine_binary_rank']>889
    assert out['ratio_29']['affine_binary_rank']==864
    return out

def right29(a,b,t):
    v,h,e,c,_=residual(a,b,t,I[a[0]])
    rec,_=paired(e,c)
    u,w,k,cnt=suffix(rec,29)
    d,n=direct(a,b,v,h,u,w)
    return d,n,u,w,k,cnt

def cohorts():
    # Digest extension on bypass lanes is reference-only and disjoint from the candidate I/O.
    from involution import end as ref,emit
    prior=j.rec6('involution')['VERIFIED']['cohorts']
    main,other=new_log(25,10),new_log(29,6)
    parts=[]
    padded=Counter();stats=Counter();jump=Counter();cuts=Counter()
    hashes=j.Hs(*prior)
    by_degree=Counter()
    witness={}
    for pos,v in j.batches6():
        level=v['level']
        sel=level>=25
        w=j.subset(v,sel)
        src=cat((one(len(level)),v['S']))
        a,b=j.rows6(w,25)
        base=wrap(src,sel,I[a[0]],a,b,w['S'][50:])
        refall=zeros(71,len(sel))
        hit29=level>=29

        if sel.any():
            A,B,T,P=words(base,25,10)
            y,aux=terminal(A,B,T,P,8,True)
            k=aux['k']
            actual=wrap(base[:71],sel,None,y,None,None,True)
            # Critical separation: neither k nor the generated right pair is passed.
            ra,rb,rt,rp,(u,w2,n)=unterminal(actual[:71,actual[71]!=0],25)
            eq(u,aux['u']);eq(w2,aux['w']);eq(n,aux['n'])
            got=wrap(actual[:71],sel,rp,ra,rb,rt)
            assert not actual[72].any()
            refall[:,sel]=y
            e,c,ratio,z,p=aux['cut']
            # Check the public 8+12 split against an unsplit 20-clock pass.
            x=aux['off']^T
            e0=prod(A[:20],x)[:20]
            c0=inv(A,20,P);c0[2:]^=prod(B[:18],x[:18])[:18]
            plain,_=clocks(e0,c0)
            eq(plain,aux['rec'])
            assert (k>=w['level']).all()

            for val,count in enumerate(np.bincount(k,minlength=36)):
                if count:by_degree[str(val)]+=int(count)
            jump.update(aux['cnt'])
            now=w['level']
            stats.update(active=len(k),stop_below_35=j.pop(k<35),no_extension=j.pop(k==25),
                         degree_35=j.pop(k==35),ordinary_prefix_then_gap=j.pop(k>now),
                         half_euclid_degree_skip=j.pop(aux['skip']),lost_degree_z25=j.pop(A[-1]==0),
                         uncompressed_agreement=len(k),zipper_agreement=len(k))
            cuts.update(before_29=j.pop(k<29),exact_29=j.pop(k==29),after_29=j.pop(k>29),
                        dividing_at_29=j.pop(p>0),scanning_zero_at_29=j.pop((p==0)&(z>0)),
                        straddling_29=j.pop((now<29)&(k>29)&((z>0)|(p>0))))
            for key,mask in [('instant_stop',k==25),('stop_29',k==29),
                             ('incomplete_29',(p>0)&(k>29)),('later_gap',k>now),
                             ('lost_high_z',A[-1]==0)]:
                if key not in witness and mask.any():
                    col=int(np.flatnonzero(mask)[0])
                    witness[key]=dict(tape_zero_based=pos+int(np.flatnonzero(sel)[col]),
                        degree=int(k[col]),first_unit_run=int(now[col]),
                        pending=int(p[col]),scanning_zeros=int(z[col]),
                        output_sha256=j.sha(j.canonical_bytes(y[:,col:col+1])))
            full=now==35
            if full.any() and sum(o['input'].shape[1] for o in parts)<2048:
                parts.append(rank_sample(A,B,T,P,full,aux))
            use=now>=29
            sub=j.subset(w,use)
            a29,b29=j.rows6(sub,29)
            base29=wrap(src,hit29,I[a29[0]],a29,b29,sub['S'][58:])
            if use.any():
                a1,b1,t1,p1=words(base29,29,6)
                d1,n1,u1,w1,k1,c1=right29(a1,b1,t1)
                # D,N identical, share the same tested K and its inverse.
                eq(d1,y[35::-1,use]);eq(n1,n[:,use]);eq(k1,k[use])
                end29=wrap(base29[:71],hit29,None,y[:,use],None,None,True)
                d2=end29[35::-1,hit29]
                # n[:,use] was derived only by numerator from these D,K.
                ra,rb,ru,rw=unzip(d2,n[:,use],29)
                rt,_=high(d2,n[:,use],58,12,I[d2[0]])
                eq(ru,u1);eq(rw,w1)
                got29=wrap(end29[:71],hit29,I[ra[0]],ra,rb,rt)
                padded.update(padded=j.pop(k1<35),no_extension=j.pop(k1==29),
                              later_gap=j.pop(k1>now[use]))
            else:end29=base29;got29=base29
        else:
            actual=got=base
            base29=wrap(src,hit29,None,zeros(30,0),zeros(29,0),None)
            end29=got29=base29
        add_log(main,base,actual,got,pos)
        add_log(other,base29,end29,got29,pos)
        if not sel.all():
            raw,_=ref.finish_raw(j.subset(v,~sel))
            refall[:,~sel]=emit(raw)
        for tag,hsh in hashes.items():
            sl=j.COHORTS[tag]
            l=max(0,sl.start-pos);r=min(len(sel),sl.stop-pos)
            if l<r:hashpart(hsh,refall[:,l:r])
    dig=j.hexes(hashes)
    for tag in prior:assert dig[tag]==prior[tag]['hashes']['D_K']
    assert sum(int(h)*n for h,n in jump.items())==sum((int(k)-25)*n for k,n in by_degree.items())
    assert sum(by_degree.values())==stats['active']
    return dict(main=finish_log(main),suffix29=finish_log(other),suffix29_active=padded,
                active25=stats,degree=by_degree,midpoint=cuts,jumps=jump,witnesses=witness,
                affine_2048_full_unit=evidence(parts),reference_extended_on_bypass_only=dig,
                reference='Round 06 involution D_K sha256. Inactive columns filled only for digest comparison.')


def stress_shapes():
    # Promised RS support, one forced gap i -> k and then a true stop.
    # Choose weights so A_i*S has first nonzero residual at offset k-i-1.
    from trace_plan import SCAN
    rng=np.random.default_rng(8892535)
    shapes=Counter()
    dig=hashlib.sha256()
    for k in range(26,36):
        roots=np.array(SCAN[:k],dtype=np.int32)
        assert len(set(map(int,roots)))==k and roots.all()
        der=np.ones(k,np.int32)
        for t in range(k):
            diff=roots^roots[t]
            diff[t]=1;der=mul(der,diff)
        weights=[]
        for i in range(25,k):
            for _ in range(64):
                x=np.ones(k,np.int32)
                for q in rng.integers(0,4096,size=i,dtype=np.int32):x=mul(x,roots)^q
                if x.all():break
            else:raise AssertionError
            weights.append(I[mul(der,x)])
        x=roots[:,None];ws=np.stack(weights,axis=1)
        s=zeros(70,len(weights))
        power=ws
        for t in range(70):
            s[t]=np.bitwise_xor.reduce(power,axis=0)
            power=mul(power,x)
        a=one(len(weights));b=a[:0];res=s
        for i in range(25):
            assert res[0].all()
            a,b,res=j.ag.forward(a,b,res,1)
        y,aux=terminal(a,b,s[50:],I[a[0]],8,True)
        aa,bb,tt,P,(u,w,n)=unterminal(y,25)
        eq(n,aux["n"])
        eq(aa,a);eq(bb,b);eq(tt,s[50:]);eq(P,I[a[0]])
        eq(u,aux['u']);eq(w,aux['w']);eq(n,aux['n'])
        d=np.zeros_like(ws);z=d.copy()
        for row in y[35::-1]:d=mul(d,x)^row
        for row in y[:35:-1]:z=mul(z,x)^row
        eq(z,ws);assert not d.any()
        assert not j.stress.divide(y[36:],F[k])[1].any()
        assert (aux['k']==k).all()
        for col,i in enumerate(range(25,k)):
            h=k-i
            d,b0,e=a[:,col:col+1],b[:,col:col+1],res[:,col:col+1]
            for _ in range(i-25):d,b0,e=j.ag.forward(d,b0,e,1)
            assert j.first(e)[0]+1==h
            D,_,r=j.ag.forward(d,b0,e,h)
            assert not r.any()
            eq(prod(F[k],D[::-1]),y[:36,col:col+1])
            shapes[str(h)]+=1
        hashpart(dig,y)
    return dict(cases=sum(shapes.values()),last_step_sizes=shapes,output_sha256=dig.hexdigest(),
                strict_crossings_29=sum(1 for i in range(25,29) for k in range(30,36)),word_errors=0)




def middle(p,q,lo,count):
    # Bilinear tariffs. Full product, transposed interpolation, or direct terms.
    if not count:return 0
    p=min(p,lo+count)
    q=min(q,lo+count)
    assert p>0 and q>0 and 0<=lo and lo+count<=p+q-1
    direct=sum(min(p,j+1)-max(0,j-q+1) for j in range(lo,lo+count))
    return min(direct,p+q-1,min(p,q)+count-1)

def inverse_cost(length,n):
    if n==1:return 0
    s=(n+1)//2
    cost=inverse_cost(length,s)
    for parity in (0,1):
        lo=(s+1-parity)//2
        stop=(n+1-parity)//2
        p=(length+1-parity)//2
        cost+=middle(p,s,lo,stop-lo)
    return cost

def high_cost(d,m,r):
    # Input deg(a)=d, length v=d. Offset 2m. Supply J=(1/a)[:m+r] separately.
    return 2*d+2*middle(d,m+r,m,r)

def linear_synthesis(t):
    return sum(i+1 for i in range(2,t+1))

def linear_division(i):
    return 3+i-1

def prefix_cost(m):
    return dict(prefix_peel=(sum(linear_division(i) for i in range(2,m+1))-1,m-1),
                second_column=(linear_synthesis(m-1),0))

def projection_cost(m,r):
    n=2*r
    return dict(reciprocal_series=(inverse_cost(m+1,m+r),0),
                offset=(high_cost(m,m,r),0),
                two_residuals=(middle(m+1,n,0,n)+middle(m,n-2,0,n-2),0))

@lru_cache(None)
def triangle(n):
    if n==1:return 1
    return min(triangle(i)+triangle(n-i)+n-1 for i in range(1,n))

def extract_cost(r,cut):
    n=2*r
    # Paired clocks including two delays, one delay, and no delays.
    steps=(3*r+sum(2*t-1 for t in range(2,r+1)),r)
    out=dict(clocks=steps)
    if cut:out['checkpoint']=(triangle(n-cut),1)
    return out

def subtotal(parts,erase):
    m=sum(a for a,_ in parts.values())
    i=sum(b for _,b in parts.values())
    return dict(M=m,I=i,packet_erase_T=39*erase,T=42*m+69*i+39*erase,parts_M_I=parts)

def both(f,b):
    M=f['M']+b['M']
    return dict(forward=f,back=b,M=M,I=f['I']+b['I'],products_T=42*M,both_T=f['T']+b['T'])

def baseline(m,r):
    assert r%2==0
    local=sum(276*i+3852 for i in range(m,m+r,2))
    min_chart=sum(48*i for i in range(m,m+r,2))
    return dict(local=local,conditional_chart_min=min_chart,target=local+min_chart)

def ordinary_price(m,r):
    n=2*r
    f=prefix_cost(m)|projection_cost(m,r)|extract_cost(r,0)
    f.update(rows=(sum(i+1 for i in range(m+1,m+r+1)),0),new_packet=(0,1))
    b=dict(peel=(sum(linear_division(i) for i in range(m+1,m+r+1)),r),
           local_pair=(linear_synthesis(r),0))
    b.update(prefix_cost(m))
    b.update(reciprocal_series=(inverse_cost(m+1,m+r),0),
             offset=(high_cost(m,m,r),0),
             right_series=(inverse_cost(m+r+1,n),0),
             reconstruct_X=(middle(r,n,0,n)+middle(n,n,0,n),0))
    rec=both(subtotal(f,1),subtotal(b,1))
    ref=baseline(m,r)
    rec.update(reference=ref,above=rec['both_T']-ref['target'])
    return rec

def conversion():
    # One fixed positive-degree slot per tick, including non-unit drop patterns.
    shrink=sum(linear_division(i) for i in range(2,18))
    extend=linear_synthesis(16)
    return dict(half_inverse=(18+shrink+extend+17,18),
                half_series=(inverse_cost(18,34)+middle(17,34,0,34),0),
                two_rhs=(34+33+4*33+1,0))

def terminal_price(m,split=False,zippered=False):
    r=35-m
    f=prefix_cost(m)|projection_cost(m,r)|extract_cost(r,8 if split else 0)
    # At tick j the selected product has degree <= r-j irrespective of h.
    # Both masked operands can always be evaluated on that single fixed grid.
    f.update(padded_pair=(linear_synthesis(r),0))
    if zippered:
        # Compact variant recomputes left quotients, does not keep V,H for direct().
        f.update(second_peel=prefix_cost(m)['prefix_peel'],
                 lift=(sum(i+1 for i in range(r+1,36)),0))
    else:f['four_products']=(36+34+35+33,0)
    f.update(conversion())
    # One shared invD[0:35] services both quotient reduction and the 70-term slice.
    b=dict(invD=(inverse_cost(36,35),1),Dprime_K_mod_D=(35+34+67+68,0),
           tail_slice=(high_cost(35,m,r),0),unzip=(sum(linear_division(i) for i in range(r+1,36)),m),
           prefix_rows=(linear_synthesis(m),0),reopen_packet=(0,1))
    p=both(subtotal(f,1),subtotal(b,0))
    # Subtract the single global 108 T closure from the outside and relocate it here.
    base=baseline(m,r)
    outside=148858-base['local']-108
    old_rank=13104-base['conditional_chart_min']
    cap=j.room6(285)+j.S3
    assert abs(cap-258750.4250819399)<1e-6
    p.update(replaced_local_T=base['local'],outside_open_T=outside,
             older_restricted_floor_T=old_rank,
             available_T=round(cap-outside,6),available_older_separate_T=round(cap-outside-old_rank,6),
             room_after_T=round(cap-outside-p['both_T'],6),
             room_after_older_separate_T=round(cap-outside-old_rank-p['both_T'],6))
    return p

def projected():
    fixed={}
    for m in j.WINDOWS:
        fixed[f'{m}_{m+4}']=ordinary_price(m,4)
    for m in (25,29):fixed[f'{m}_35']=ordinary_price(m,35-m)
    assert [fixed[f'{m}_{m+4}']['reference']['target'] for m in j.WINDOWS]==[14184,19368,24552]
    tail={name:terminal_price(*args) for name,args in [
        ('direct_25',(25,)), ('compact_29',(25,True)), ('rolling_exit',(25,True,True)), ('direct_29',(29,))]}
    a=fixed['25_29']['both_T'];b=fixed['29_35']['both_T'];c=fixed['25_35']['both_T']
    u=tail['direct_25']['both_T']
    t=tail['direct_29']['both_T']
    split=dict(two_standalone_rows=a+b,one_rows=c,model_difference_rows=a+b-c,
               separate_25_29_plus_exit_29=a+t,direct_25=u,model_difference_terminal=a+t-u)
    return dict(pilots_and_regular=fixed,tail=tail,comparison=split,
            tariff=dict(M=42,I=69,packet_erase=39,squaring=0,constant_linear=0,
                        scalar_inverse_cleanup_except_packets=None,coherent_mask_gates=None),
            assumptions='Fixed arithmetic slots with linear interpolation and register selections supplied. No discount for stops. Upper tariffs for the algebraic formulas, not lower bounds on circuits.',
            physical_T=None,new_score=None,net_saving=None,build=False,**VIRTUAL)

def write(name,obj):
    data=json.dumps(obj,ensure_ascii=False,indent=2,sort_keys=True,allow_nan=False)+'\n'
    path=ROOT/name
    if '--replay' in sys.argv:assert path.read_text(encoding='utf-8')==data
    else:path.write_text(data,encoding='utf-8')
    print(name,j.digest(path),flush=True)

def main():
    assert j.sha(j.data6())==j.rec6('tape')['VERIFIED']['hash']
    pr=projected()
    print('PROJECTED',[(k,v['both_T']) for k,v in (pr['pilots_and_regular']|pr['tail']).items()],flush=True)
    stress=stress_shapes()
    print('VERIFIED directed additions',stress,flush=True)
    late=cohorts()
    print('VERIFIED terminal',late['active25'],late['midpoint'],flush=True)
    ports=pilots()
    ver=dict(scope='RS fixed interfaces. Word-level arithmetic only. No gate run.',
             source_sha256=j.sha(j.data6()),windows=ports,late=late,extra_directed=stress,
             packet_control_and_occupied_bypass_errors=0,**VIRTUAL)
    summary={k:{x:r[x] for x in ('M','I','both_T')} for k,r in (pr['pilots_and_regular']|pr['tail']).items()}
    note=dict(track='max_tail',
              scope='25 to 35 direct padded D,K on level>=25. Separate 29 and three supplied-control pilots, fixed arithmetic clock model.',
              verified=dict(rows=103078,word_errors=0,late_25=late['active25'],midpoint=late['midpoint'],
                          late_29=late['suffix29']['stats'],extra_directed=stress,
                          ranks={k:v['affine_binary_rank'] for k,v in late['affine_2048_full_unit'].items()},
                          **VIRTUAL),
              projected=dict(terms=summary,comparison=pr['comparison'],
                             direct_room_285_T=pr['tail']['direct_25']['room_after_T'],
                             with_separate_older_floor_T=pr['tail']['direct_25']['room_after_older_separate_T'],
                             build=False,net_saving=None,**VIRTUAL),
              missing=['Coherent enable, gap and padding selection, controller cleanup and earlier cuts',
                       'Reversible register allocation for prefix, both residuals, conversion and carries',
                       'Physical gates, HMR signs, phase, global Q, modified Chien masks and full net charge'],
              build=False,net_saving=None)
    write('receipt.json',dict(VERIFIED=ver,PROJECTED=pr))
    write('handoff.json',note)
if __name__=='__main__':main()


