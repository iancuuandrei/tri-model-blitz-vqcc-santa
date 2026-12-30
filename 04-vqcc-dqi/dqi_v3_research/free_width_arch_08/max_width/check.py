# SPDX-License-Identifier: Apache-2.0
"""One live enable and one masked reciprocal. All 10 edges of a 4-cut E
window are executed as gates. Raw conversion on words only. No old moments
or previous branch decisions in either transformation. Apache-2.0 primitives
from rounds 01..06 and their dependencies retain the original attribution.
"""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import eight as j
from rows35 import wire_layout, make, clear, pa, pack, equal
from hybrid import mixed, couple
from recent import last
from mask3 import flip
from unit import mask
from pivot import add, zero, xorprod, payprod
from hwalk import peel_one
import collections, json, hashlib
np, ag = j.np, j.ag
C = 852
WORDS, STEPS = wire_layout()
N = 103078
BASE = Path(__file__).resolve().parent
TAG = WORDS[0][:3]
assert all(STEPS[i][2][0][0] != 0 for i in range(35))

# -------- Control logic. No lane selection in this part or in the kernels.
def nz(s,x,bit):
    s.x(bit)
    zero(s,x,bit)

def if_tag(s,code,bit,pivot=None):
    """XOR [not C and tag=code (and pivot!=0 when present)]."""
    assert 2<=code<=5
    k=[w for i,w in enumerate(TAG) if code>>i&1]
    for w in k:s.x(w)
    s.x(C)
    zero(s,TAG,bit,C)
    if pivot is not None:zero(s,TAG+pivot,bit,C)
    s.x(C)
    for w in k:s.x(w)

def mark(s,bit,code,x,back):
    # x=0 on the selected subspace prior to marking. Its low bits park
    # the previous contents of word 0, even if they look like another tag.
    if not back:pa.cswap(s,bit,TAG,x[:len(TAG)])
    for i,w in enumerate(TAG):
        if code>>i&1:s.cx(bit,w)
    if back:pa.cswap(s,bit,TAG,x[:len(TAG)])

def increment(s,p,d0,ctrl):
    # mask3.flip is a controlled XOR increment, with one control fixed zero.
    t=s.alloc(1)
    flip(s,d0,p,t,ctrl)
    s.release(t)

def latch(s,start,i,p,back):
    """On a zero pivot, move the active lane into a unique dormant class."""
    d,_,e=STEPS[i]
    code=i-start+2
    z=s.alloc(1)
    if back:
        if_tag(s,code,z)
        s.cx(z,C)
        mark(s,z,code,e[0],True)
        increment(s,p,d[0],z)
        zero(s,e[0],z,C)
    else:
        zero(s,e[0],z,C)
        increment(s,p,d[0],z)
        mark(s,z,code,e[0],False)
        s.cx(z,C)
        if_tag(s,code,z)
    s.release(z)

def leading_zero(s,qs,ctrl,target):
    # Split the test instead of holding a 36-control AND staircase.
    if len(qs)==1:
        zero(s,qs[0],target,ctrl)
        return
    a=s.alloc(1)
    zero(s,qs[0],a,ctrl)
    leading_zero(s,qs[1:],a,target)
    zero(s,qs[0],a,ctrl)
    s.release(a)

def launch(s,code,x,p,back):
    # The predicate is disjoint from all old successes. During the jump
    # the old success bit lives implicitly as nz(p), so 24 clean bits remain.
    t=s.alloc(1)
    if not back:
        if_tag(s,code,t,x)
        nz(s,p,C)
    s.swap([C],[t])
    if back:
        nz(s,p,C)
        if_tag(s,code,t,x)
    s.release(t)

def merge(s,k,h,p,back):
    # Ascending h. After adjoining h to the already active shorter jumps,
    # precisely this jump has Q[0:h-1]=0 on the merged subspace.
    a,b,_=STEPS[k]
    if not back:increment(s,p,a[0],C)
    t=s.alloc(1)
    if back:s.swap([C],[t])
    if not back:nz(s,p,t)
    leading_zero(s,b[:h-1],t,C)
    if back:nz(s,p,t)
    if not back:s.swap([C],[t])
    s.release(t)
    if back:increment(s,p,a[0],C)

# -------- Arithmetic on an arbitrary bypass. Only 24 bits past the packet.
def scale(s,r,t,y,times):
    # t=C/r. The stale word after the controlled exchange equals y_new
    # times t+(1+C)r for multiplication, or times Cr for division.
    v=s.alloc(12)
    xorprod(s,r if times else t,y,v)
    pa.cswap(s,C,y,v)
    debt=s.hmr(v)
    if times:s.x(C)
    f,drop=mask(s,C,r)
    if times:add(s,t,f)
    payprod(s,f,y,debt)
    s.settle(debt)
    if times:add(s,t,f)
    drop()
    if times:s.x(C)

def triangular(s,d,t,y,times):
    for k in (range(len(y)-1,-1,-1) if times else range(len(y))):
        if times:scale(s,d[0],t,y[k],True)
        for i in range(1,min(k+1,len(d))):
            a,drop=mask(s,C,d[i])
            xorprod(s,a,y[k-i],y[k])
            drop()
        if not times:scale(s,d[0],t,y[k],False)

def reciprocal_series(s,w):
    """Involution U -> 1/U mod z^(h+1), h=2..4. After the exchange
    t=C*U0, z_i=U_i/U0^2. The odd and even updates use w=U w^2.
    HMR signs of all old U_i are paid from the exchanged t before corrections.
    """
    h=len(w)-1
    assert 2<=h<=4
    t=make(s,w[0])
    pending=[]
    for y in w[1:]:
        v=s.alloc(12)
        ag.times_square(s,t,y,v)
        pa.cswap(s,C,y,v)
        pending.append((y,s.hmr(v)))
    pa.cswap(s,C,w[0],t)
    for y,debt in pending:
        ag.times_square(s,t,y,debt,True)
        s.settle(debt)
    if h>=3:
        u=s.alloc(12)
        xorprod(s,t,w[1],u)
        ag.times_square(s,u,w[1],w[3])
        if h==4:ag.times_square(s,u,w[2],w[4])
        ag.erase_product(s,t,w[1],u)
    ag.times_square(s,w[1],t,w[2])
    if h==4:ag.times_square(s,w[2],t,w[4])
    clear(s,w[0],t)

def upper(s,d,q,w):
    # Change w <-> f=w/d, once for the whole high product. The controlled
    # middle product in hybrid.couple skips the h low coefficients.
    t=make(s,d[0])
    triangular(s,d,t,w,False)
    couple(s,d[1:],[],w,q)
    triangular(s,d,t,w,True)
    clear(s,d[0],t)

def wrap(s,w,tail):
    """XOR [wU]_(h+1:) into tail, wU=1 mod z^(h+1). Normalize
    w/w0=(1,J,K,L); U/U0=(1,J,K+J^2,L+J^3). No original U is kept.
    """
    h=len(w)-1
    assert h in (2,3) and len(tail) in (2,4)
    t=make(s,w[0])
    for y in w[1:]:scale(s,w[0],t,y,False)
    J,K=w[1:3]
    a,drop=mask(s,C,J)
    if h==2:
        ag.times_square(s,J,a,tail[0])
    else:
        ops=ag.square_ops()
        for _ in range(2):s.apply_linear(a,ops)
        add(s,a,tail[0])
        for _ in range(2):s.apply_linear(a,ops[::-1])
    drop()
    a,drop=mask(s,C,K)
    dst=tail[4-(h+1)]
    ops=ag.square_ops()
    s.apply_linear(a,ops)
    add(s,a,dst)
    s.apply_linear(a,ops[::-1])
    ag.times_square(s,J,a,dst)
    if h==3:xorprod(s,J,a,w[3])
    drop()
    if h==3:
        # J^2(L+JK), then restore L.
        a,drop=mask(s,C,w[3])
        ag.times_square(s,J,a,tail[1])
        drop()
        a,drop=mask(s,C,K)
        xorprod(s,J,a,w[3])
        drop()
    for y in w[1:]:scale(s,w[0],t,y,True)
    clear(s,w[0],t)

def tail_update(s,d,q,w,y,back):
    if not y:return
    def transform(a,times):
        t=make(s,a[0])
        triangular(s,a,t,y,times)
        clear(s,a[0],t)
    transform(d if back else w+q,True)
    wrap(s,w,y)
    reciprocal_series(s,w)
    for k,r in enumerate(q[:len(y)]):
        a,drop=mask(s,C,r)
        for b,v in zip(w,y[k:]):xorprod(s,a,b,v)
        drop()
    reciprocal_series(s,w)
    transform(w+q if back else d,False)

def route(s,source,dest,back):
    # Physical row layout is the same after h units and after a jump.
    # This permutation is conditional. No free relabeling on the skip path.
    at=source.copy()
    moves=[]
    for i,reg in enumerate(dest):
        if reg==at[i]:continue
        k=at.index(reg,i+1)
        moves.append((at[i],at[k]))
        at[i],at[k]=at[k],at[i]
    assert at==dest
    for a,b in (reversed(moves) if back else moves):pa.cswap(s,C,a,b)

def jump(s,start,end,k,h,p,back):
    i=k-h
    d,q,e=STEPS[i]
    a,b,_=STEPS[k]
    w=e[h-1:2*h]
    tail=e[2*h:2*(end-i)]
    code=i-start+2
    source=w+q+e[:h-1]+d
    if back:
        merge(s,k,h,p,True)
        route(s,source,a+b,True)
        tail_update(s,d,q,w,tail,True)
        upper(s,d,q,w)
        reciprocal_series(s,w)
        mark(s,C,code,e[0],False)
        launch(s,code,e[h-1],p,True)
    else:
        launch(s,code,e[h-1],p,False)
        mark(s,C,code,e[0],True)
        reciprocal_series(s,w)
        upper(s,d,q,w)
        tail_update(s,d,q,w,tail,False)
        route(s,source,a+b,False)
        merge(s,k,h,p,False)

def kernel(s,start,p,back,observe):
    end=start+4
    ledger=collections.Counter()
    def bill(label,fun,*args):
        t=s.t_count()
        val=fun(*args)
        ledger[label]+=s.t_count()-t
        assert s.live==865 and not s.hmr_targets and not s.hmr_paid
        assert not any(s.v[i] for i in s.spare)
        return val
    for k in (range(end,start,-1) if back else range(start+1,end+1)):
        i=k-1
        d,q,e=STEPS[i]
        if back:observe(k,p)
        if back:
            for h in range(k-start,1,-1):
                bill('jump_'+str(h),jump,s,start,end,k,h,p,True)
        if not back:bill('stop_latch',latch,s,start,i,p,False)
        if k==end:p=bill('unit',last,s,d,q,e[:2],p,back)
        else:p=bill('unit',mixed,s,d,q,e[:2*(end-i)],[],p,back)
        if back:bill('stop_latch',latch,s,start,i,p,True)
        if not back:
            for h in range(2,k-start+1):
                bill('jump_'+str(h),jump,s,start,end,k,h,p,False)
            observe(k,p)
    return p,dict(ledger)

# -------- Raw T <-> E. A word algorithm with no supplied old data.
def mul_x(r,a,ri):
    # r contains m coefficients in decreasing X order, X=1/z.
    v=j.mul(a[1:],j.mul(ri,r[0]))
    v[:-1]^=r[1:]
    return v

def displacement(a,b):
    # Compute X^(2m) / rev_{m-1}(B) modulo rev_m(A). The second
    # Euclidean component is seeded with X^(2m), never with past samples.
    n=a.shape[1];m=len(b)
    r=j.blank(m,n);r[0]=1
    ri=j.I[a[0]]
    for _ in range(m+1):r=mul_x(r,a,ri)
    out=j.blank(8,n)
    stack=[(np.arange(n),a,b,j.blank(m,n),r)]
    while stack:
        ids,d,q,u,v=stack.pop()
        if not len(q):
            assert (d==1).all()
            out[:,ids]=u[:8]
            continue
        for lead,sub in j.groups(j.first(q)):
            h=lead+1
            assert h<=len(q)
            ix=ids[sub]
            dn,qn,f=peel_one(d[:,sub],q[:,sub],h)
            y=v[:,sub]
            z=j.mul(y,f[0])
            aa=a if len(ix)==n else a[:,ix]
            for coeff in f[1:]:
                z=mul_x(z,aa,ri[ix])^j.mul(y,coeff)
            stack.append((ix,dn,qn,y,u[:,sub]^z))
    return out

def chart8(a,b,t,back):
    a,b,t=(x.astype(np.int32) for x in (a,b,t))
    p=displacement(a,b)
    return ag.solve(t^p,a,8) if back else j.prod(a[:8],t)[:8]^p

def ids(regs):return [r[0]//12 for r in regs]

def change_frame(z,on,m,back):
    # Word-only multiplexing. Uses current frame, the supplied control and
    # no external references. The 71-word permutation is implicit in STEPS.
    d,q,t=STEPS[m]
    ii=np.flatnonzero(on)
    if not len(ii):return
    ix=np.ix_(ids(t[:8]),ii)
    z[ix]=chart8(z[np.ix_(ids(d),ii)],z[np.ix_(ids(q),ii)],z[ix],back)

# -------- Independent fixtures and assertions. Never used as circuit inputs
# except for the raw port and the supplied enable at that port.
def original(v):
    return np.vstack((np.ones((1,len(v['level'])),np.uint16),v['S'].astype(np.uint16)))

def arrivals(v,m):
    """Ordinary prefixes from the tape and nonordinary arrivals by replay
    of the first 2m moments. The latter are deliberately not inferred from
    the length of the initial string of units.
    """
    z=original(v)
    on=v['level']>=m
    d,q,_=STEPS[m]
    key=ids(d+q)
    if on.any():
        w=j.subset(v,on)
        z[np.ix_(key,np.flatnonzero(on))]=np.vstack(j.rows6(w,m))
    ix=np.flatnonzero(~on)
    if len(ix):
        s=v['S'][:2*m,ix]
        a=j.homogeneous(len(ix))
        todo=[(ix,a,a[:0],s)]
        while todo:
            ix,a,b,e=todo.pop()
            if len(b)==m:
                on[ix]=True
                z[np.ix_(key,ix)]=np.vstack((a,b))
                continue
            for u,sub in j.groups(j.first(e[:m-len(b)])):
                h=u+1
                if len(b)+h<=m:
                    todo.append((ix[sub],*ag.forward(a[:,sub],b[:,sub],e[:,sub],h)))
    return z,on

def direct_residual(a,s,m,n):
    return np.stack([np.bitwise_xor.reduce(j.mul(a,s[m+k:2*m+k+1][::-1]),axis=0)
                     for k in range(n)])

def example_paths(rem):
    yield ()
    for h in range(1,rem+1):
        for rest in example_paths(rem-h):
            yield (h,)+rest

def synthetic(raw,m):
    # All ordered compositions of 0..4 and arbitrary nontrivial gap heads.
    # These are E-port stress tests, not additional weighted trajectories.
    rng=np.random.default_rng(81400+m)
    d,q,e=STEPS[m]
    parts=[]
    for path in example_paths(4):
        z=raw[:,:16].copy()
        a,b=z[ids(d)].astype(np.int32),z[ids(q)].astype(np.int32)
        for h in path:
            u=j.blank(2*h,16)
            u[h-1:]=rng.integers(1,4096,size=(h+1,16),dtype=np.int32)
            a,b,_=ag.forward(a,b,u,h)
        tail=j.blank(2*(4-sum(path)),16)
        for h in reversed(path):
            a,b,tail=ag.backward(a,b,tail,h)
        j.eq(a,z[ids(d)])
        j.eq(b,z[ids(q)])
        z[ids(e[:8])]=tail
        parts.append(z)
    return np.hstack(parts)

def physical(z,lev,m,k):
    y=z.copy()
    for i in range(m,k):
        hit=lev==i
        if not hit.any():continue
        pos=2*i+1
        assert not z[pos,hit].any()
        y[pos,hit]=z[0,hit]&7
        y[0,hit]=(z[0,hit]&0xfff8)^(i-m+2)
    return y

def expected(start,on,m,events,s=None):
    """Reference via the independent forward recurrence. At each k only a
    single incoming edge can fire. A pending gap is still a full input.
    """
    z=start.copy()
    lev=np.where(on,m,-1)
    records=[]
    for k in range(m+1,m+5):
        for h in range(1,k-m+1):
            i=k-h
            ii=np.flatnonzero(lev==i)
            if not len(ii):continue
            d,q,e=STEPS[i]
            assert not z[np.ix_(ids(e[:h-1]),ii)].any()
            ix=ii[z[ids(e)[h-1],ii]!=0]
            if not len(ix):continue
            a,b,v=ag.forward(*(z[np.ix_(ids(r),ix)].astype(np.int32)
                                 for r in (d,q,e[:2*(m+4-i)])),h)
            da,db,de=STEPS[k]
            z[np.ix_(ids(da+db+de[:len(v)]),ix)]=np.vstack((a,b,v))
            lev[ix]=k
            events[f'{i}->{k}']+=len(ix)
        active=lev==k
        records.append((active,np.where(active,j.I[z[2*k-1]],0).astype(np.uint16),
                        physical(z,lev,m,k)))
    if s is not None:
        for i in range(m,m+4):
            ii=np.flatnonzero(lev==i)
            if not len(ii):continue
            a=z[np.ix_(ids(STEPS[i][0]),ii)]
            rem=direct_residual(a,s[:,ii],i,70-2*i)
            assert not rem[:m+4-i].any()
            terminal=~rem.any(axis=0)
            events['true_stop_at_'+str(i)]+=j.pop(terminal)
            events['pending_past_end']+=j.pop(~terminal)
    return records

def plane(a):
    return int.from_bytes(np.packbits(a,bitorder="little").tobytes(),"little")

def unpack(s,words):
    count=(s.n+7)//8
    out=np.zeros((len(words),s.n),np.uint16)
    for k,w in enumerate(words):
        for bit,wire in enumerate(w):
            a=np.frombuffer(s.v[wire].to_bytes(count,'little'),np.uint8)
            out[k]^=np.unpackbits(a,bitorder='little',count=s.n).astype(np.uint16)<<bit
    return out

def check_gates(m,start,on,stages):
    n=len(on)
    before=pack(start)+[plane(on)]
    sim=pa.g.ExactGateSim(before,n,36,853)
    orig=sim.v.copy()
    phase=0
    def observe(k,p):
        ref,packet,y=stages[k-m-1]
        assert sim.v[C]==plane(ref)
        equal(sim,[p],packet[None,:])
        equal(sim,WORDS,y)
        assert sim.phase==phase and sim.live==865
    p=make(sim,STEPS[m][0][0])
    equal(sim,[p],np.where(on,j.I[start[2*m-1]],0)[None,:])
    assert sim.t_count()==69
    p,f=kernel(sim,m,p,False,observe)
    fw=sim.t_count()
    assert fw==69+sum(f.values())
    mid,ops=sim.next_mid,sim.ops.copy()
    phase=ag.phase_probe(sim,853)
    for w in p:
        sim.z_ext(w,sim.one)
        phase^=sim.v[w]
    aft=sim.ops.copy()
    p,r=kernel(sim,m,p,True,observe)
    equal(sim,[p],np.where(on,j.I[start[2*m-1]],0)[None,:])
    assert sim.v[:853]==orig[:853]
    clear(sim,STEPS[m][0][0],p)
    rev=sim.t_count()-fw
    assert rev==39+sum(r.values())
    rec=ag.measurement(sim,orig,phase,ops,mid,n,fw,rev,aft)
    rec.update(inside_forward_T=fw-69,inside_return_T=rev-39,
               both_inside_T=fw+rev-108,forward_details=f,return_details=r,
               fixed_order_edges=10,all_words_control_packet_checks=8)
    return rec,unpack(sim,WORDS),np.unpackbits(np.frombuffer(sim.v[C].to_bytes((n+7)//8,'little'),
                           np.uint8),bitorder='little',count=n).astype(bool)

def experiment(m):
    # A single bit-sliced run contains both interfaces. A second copy of
    # (1,S), C=0, is appended only where the two required controls differ.
    # This avoids counting either the repeated lanes or stress rows as data.
    total=N+256+j.pop(j.data6()[:,70]<m+4)
    start=np.empty((71,total),np.uint16)
    on=np.zeros(total,bool)
    refs=[(np.zeros(total,bool),np.zeros(total,np.uint16),
           np.empty_like(start)) for _ in range(4)]
    fixed=np.arange(N)
    count=N
    regular=np.zeros(N,bool)
    events=collections.Counter()
    extras=collections.Counter()
    reference=hashlib.sha256()
    fixedin=hashlib.sha256()
    fixedout=hashlib.sha256()
    tested=0
    for pos,v,sel,A,B,T,D,Q in j.batches8(m):
        assert pos==tested
        n=len(sel); sl=slice(pos,pos+n)
        tested+=n
        z,c=arrivals(v,m)
        old=original(v)
        ii=np.flatnonzero(sel)
        assert not np.any(sel&~c)
        raw=old.copy()
        dst=old.copy()
        di,qi,ti=STEPS[m]
        df,qf,_=STEPS[m+4]
        j.eq(z[np.ix_(ids(di+qi+ti[:8]),ii)],np.vstack((A,B,T)))
        raw[np.ix_(ids(di+qi),ii)]=np.vstack((A,B))
        dst[np.ix_(ids(df+qf),ii)]=np.vstack((D,Q))
        fixedin.update(j.canonical_bytes(raw))
        fixedout.update(j.canonical_bytes(dst))
        reference.update(j.canonical_bytes(z))
        regular[sl]=sel
        # The operation receives no v, old S, f, reference A/B or output.
        change_frame(z,c,m,False)
        ix=np.flatnonzero(c)
        j.eq(z[np.ix_(ids(ti[:8]),ix)],direct_residual(z[np.ix_(ids(di),ix)],v['S'][:,ix],m,8))
        j.eq(z[:,~c],old[:,~c])
        start[:,sl]=z
        on[sl]=c
        exp=expected(z,c,m,events,v['S'])
        j.eq(exp[-1][2][:,sel],dst[:,sel])
        assert exp[-1][0][sel].all()
        for (u,p,y),(a,b,r) in zip(refs,exp,strict=True):
            u[sl]=a;p[sl]=b;y[:,sl]=r
        # The inactive payload is the entire original 71 words, including
        # arbitrary values at the head of the putative regular step.
        idx=np.flatnonzero(c&~sel)
        part=slice(count,count+len(idx))
        fixed[pos+idx]=np.arange(part.start,part.stop)
        start[:,part]=old[:,idx]
        for u,p,y in refs:y[:,part]=old[:,idx]
        count=part.stop
        events['prefix_regular_at_entry']+=j.pop(v['level']>=m)
        events['prior_gap_arrived']+=j.pop(c&(v['level']<m))
    assert tested==N
    more=synthetic(start[:,np.flatnonzero(on)[:16]],m)
    stress=len(more[0])
    assert stress==256
    end=count+stress
    assert end<=total
    part=slice(count,end)
    start[:,part]=more
    on[part]=True
    exp=expected(more,on[part],m,extras)
    for (u,p,y),(a,b,r) in zip(refs,exp,strict=True):
        u[part]=a;p[part]=b;y[:,part]=r
    refs=[(u[:end],p[:end],y[:,:end]) for u,p,y in refs]
    start=start[:,:end];on=on[:end]
    assert len(extras)==10
    j.eq(on[fixed],regular)
    j.eq(refs[-1][0][fixed],regular)
    assert not refs[-1][1][fixed[~regular]].any()
    assert hashlib.sha256(j.canonical_bytes(refs[-1][2][:,fixed])).hexdigest()==fixedout.hexdigest()
    controls=[]
    for k,(u,p,y) in enumerate(refs,m+1):
        controls.append(dict(degree=k,arrivals=j.pop(u[:N]),dormant=j.pop(on[:N]&~u[:N]),
           enable_sha256=j.sha(u[:N].astype('<u2')),packet_sha256=j.sha(p[:N].astype('<u2'))))
    stats=dict(sorted(events.items()))
    print('PORT',m,'real',N,'supplied',j.pop(on[:N]),'fixed',j.pop(regular),
          'simulation',end,'events',stats,flush=True)
    rec,after,on1=check_gates(m,start,on,refs)
    j.eq(on1,on)
    j.eq(after,start)
    # This conversion sees only the actual state returned by the inverse.
    verify=hashlib.sha256()
    for pos in range(0,N,4096):
        sl=slice(pos,min(pos+4096,N))
        change_frame(after[:,sl],on1[sl],m,True)
        verify.update(j.canonical_bytes(after[:,sl]))
    assert verify.hexdigest()==reference.hexdigest()
    assert hashlib.sha256(j.canonical_bytes(after[:,fixed])).hexdigest()==fixedin.hexdigest()
    real=j.pop(on[:N]);done=j.pop(refs[-1][0][:N])
    stops=sum(v for k,v in events.items() if k.startswith('true_stop_at_'))
    pending=events['pending_past_end']
    assert done+stops+pending==real
    assert all(events[f'{m+t}->{m+t+1}'] for t in range(4))
    crossings={str(h):sum(events[f'{i}->{i+h}'] for i in range(m,m+5-h)) for h in range(1,5)}
    print('GATES',m,rec['both_inside_T'],rec['peak_Q'],rec['sign_lane_pairs'],
          'stops',stops,'pending',pending,'jumps',crossings,flush=True)
    return dict(real_samples=N,fixed_active=j.pop(regular),fixed_bypass=N-j.pop(regular),
        actual_entry=real,actual_exit=done,no_arrival_at_entry=N-real,
        early_stops=stops,crosses_right_cut=pending,jumps_by_length=crossings,events=stats,
        fixed_input_sha256=fixedin.hexdigest(),fixed_output_sha256=fixedout.hexdigest(),
        actual_input_restored_sha256=verify.hexdigest(),actual_E_sha256=hashlib.sha256(j.canonical_bytes(start[:,:N])).hexdigest(),
        actual_output_sha256=hashlib.sha256(j.canonical_bytes(refs[-1][2][:,:N])).hexdigest(),
        active_controls=controls,additional_bypass_copies=count-N,stress_rows=stress,
        stress_edges=dict(sorted(extras.items())),gates=rec,
        gate_signs_on_original_103078=(rec['HMR_forward']+rec['HMR_return'])*N)

def save(name,doc):
    (BASE/name).write_text(json.dumps(doc,ensure_ascii=False,allow_nan=False,indent=2)+'\n',encoding='utf-8')

def main():
    source_hash=j.sha(j.data6())
    assert source_hash==j.rec6('tape')['VERIFIED']['hash']
    tables={str(m):experiment(m) for m in j.WINDOWS}
    verified=dict(track='max_width',samples_per_window=N,tape_sha256=source_hash,
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        scope='Supplied arrival bit and reciprocal at the E port. Each of four unit and six jump edges is gated, including packet transitions, tags, selection, permutation, cleanup and inverse. Same execution also verifies the fixed common-enable interface.',
        raw_conversion=dict(scope='Word-only T <-> E using current A,B,T or A,B,E. No gate or width estimate.',
            gates=None,HMR=None,Q=None),
        live=dict(data=852,enable=1,masked_packet=12,free_at_boundaries=24,persistent_history_flags=0),
        windows=tables)
    projected=dict(build=False,net_saving=None,new_score=None,global_Q=None,full_T=None,
        raw_chart_T=None,across_windows_T=None,
        missing=['Coherent initial arrival at m','Gate implementation of T <-> E and its inverse',
                 'Continuation of tagged degrees across a raw cut and true exit',
                 'Complete prefix, terminal and Chien integration'])
    save('receipt.json',dict(VERIFIED=verified,PROJECTED=projected))
    compact={m:dict(real=r['real_samples'],fixed_active=r['fixed_active'],arrive=r['actual_entry'],
                 exit=r['actual_exit'],early_stop=r['early_stops'],pending=r['crosses_right_cut'],
                 jumps=r['jumps_by_length'],inside_T=r['gates']['both_inside_T'],
                 peak_Q=r['gates']['peak_Q'],HMR_sign_pairs=r['gates']['sign_lane_pairs'])
             for m,r in tables.items()}
    save('handoff.json',dict(track='max_width',scope=verified['scope'],verified=compact,
       projected=projected,missing=projected['missing'],build=False,net_saving=None))
    print('VERIFIED',j.digest(BASE/'receipt.json'),j.digest(BASE/'handoff.json'),flush=True)

if __name__=='__main__':main()
