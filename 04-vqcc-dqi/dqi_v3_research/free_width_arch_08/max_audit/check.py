# SPDX-License-Identifier: Apache-2.0
"""Independent audit of the Google VQCC DQI RS interfaces.
Run locally under ../guard.py.  Archive code is used as the system under
test, never as a writer. Reference moments are assertions, not join inputs.
"""
import sys
from pathlib import Path
from collections import Counter
import hashlib
import json
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import eight as j
import combined
from rows35 import wire_layout, make, clear, pack, pa
from path35 import advance, transfer
from involution import emit, recover, detect, F
from core import K76, data as native
from trace_plan import FULL, SCAN, plan
import trace_plan
np, mul, I, eq, pop = j.np, j.mul, j.I, j.eq, j.pop
CUTS = tuple(range(9, 35, 2))
N = 103078
NW = 102400
def hashed(x):
    return hashlib.sha256(j.canonical_bytes(x)).hexdigest()
def at_cut(k):
    _, steps = wire_layout()
    a,b,_ = steps[k]
    return [w[0]//12 for w in a+b]
def coeff(d,s,i):
    return np.bitwise_xor.reduce(mul(d,s[i+1-len(d):i+1][::-1]),axis=0)
def eval_poly(p,x):
    r = 0
    for a in p[::-1]:
        r = mul(r,x)^a
    return r
def bitvec(x):
    return int.from_bytes(np.packbits(x,bitorder="little").tobytes(),"little")


def derivative_check(A):
    """Is A' a unit modulo the degree-m polynomial in X? gcd(A,sqrt(A'))."""
    n=A.shape[1]
    bad=np.zeros(n,bool)
    work=[(np.arange(n),A,j.S[A[1::2]])]
    while work:
        ix,a,b=work.pop()
        for d,sel in j.groups(j.degree(b)):
            if d<0:
                bad[ix[sel]]=len(a)>1
            elif d>0:
                low=b[:d+1,sel]
                rem=j.divide_one(a[:,sel],low)[1]
                work.append((ix[sel],low,rem))
    return bad

def census(tape):
    """External oracle from original moments, using direct convolution.
    The values on the tape are only checked, never used to step a row.
    """
    assert len(tape)==N
    eq(j.source(),tape[:102414,:70])
    eq(j.extras(),tape[102414:,:70])
    hist = np.bincount(np.random.default_rng(0x76D310).choice(36,size=NW,p=j.p.weights()),minlength=36)
    weight = np.repeat(np.arange(36),hist)
    raw = np.empty((N,19),np.uint16)
    raw[:,0]=1
    raw[:,1:]=tape[:,:18]
    ctl = np.zeros(N,bool)
    lev = np.zeros(N,np.int32)
    trouble = np.zeros(N,bool)
    tab = {k:Counter() for k in CUTS}
    first = {}
    widths = {k:Counter() for k in j.WINDOWS}
    wh = {k:hashlib.sha256() for k in j.WINDOWS}
    wp = {k:hashlib.sha256() for k in j.WINDOWS}
    for pos,u in j.pieces(tape,4096):
        s=u[:70]
        n=s.shape[1]
        a=j.homogeneous(n)
        b=a[:0]
        live=np.ones(n,bool)
        steps=np.zeros(n,np.int32)
        frames={}
        for m in range(36):
            if m==9:
                ctl[pos:pos+n]=live
                raw[np.ix_(pos+np.flatnonzero(live),at_cut(9))]=np.vstack((a,b))[:,live].T
            if m in CUTS or m==35:
                frames[m]=(a,b,live)
            if m==35:break
            e0,e1=coeff(a,s,2*m),coeff(a,s,2*m+1)
            live=live & (e0!=0)
            steps+=live
            x=I[e0]*live
            y=mul(e1,j.sq(x))
            L=mul(x,I[a[0]])
            M=mul(y^(mul(L,a[1]) if m else 0),I[a[0]])
            eq(np.stack((L,M)),u[71+2*m:73+2*m])
            d=j.blank(m+2,n)
            d[:-1]=mul(L,a)
            d[1:]^=mul(M,a)
            if m:d[2:]^=b
            a,b=d,a
        lev[pos:pos+n]=steps
        eq(steps,u[70])
        for k,r in tab.items():
            a,b,old=frames[k]
            new=frames[k+2][2]
            assert not (new & ~old).any()
            off=old & ~new
            z=off & (np.arange(pos,pos+n)<NW)
            bad=new & (a[-1]==0)
            trouble[pos:pos+n]|=bad
            T=s[2*k:2*k+4]
            # Inactive J4: diagonal 1, all strict diagonals zero. If the old
            # packet survives, the inverse in scale() is 1 XOR 1/a0.
            delta=mul(I[a[0]],T)
            wrong=off & delta.any(axis=0)
            assert a[0,old].all() and (wrong==(off & T.any(axis=0))).all()
            r.update(incoming=pop(old),enabled=pop(new),drop=pop(off),
                     drop_weighted=pop(z),stale_HMR_nonzero=pop(wrong),
                     A_z_lead_zero=pop(bad))
            if bad.any() and 'lead' not in first:
                i=int(np.flatnonzero(bad)[0])
                first['lead']=dict(index=pos+i,k=k,A_z=a[:,i].tolist())
            if wrong.any() and 'stale' not in first:
                i=int(np.flatnonzero(wrong)[0])
                first['stale']=dict(index=pos+i,k=k,A0=int(a[0,i]),p=int(I[a[0,i]]),
                                    T=T[:,i].tolist(),unpaid=delta[:,i].tolist())
        for k,t in widths.items():
            a,b,c=frames[k]
            d,q,on=frames[k+4]
            t.update(active=pop(on),off=pop(~on),changes_at_middle=pop(frames[k+2][2]&~on))
            wh[k].update(j.canonical_bytes(np.vstack((a,b,s[2*k:2*k+8],d,q))[:,on]))
    for k in j.WINDOWS:
        for pos,v,sel,a,b,t,d,q in j.batches8(k):
            eq(sel,lev[pos:pos+len(sel)]>=k+4)
            if a.shape[1]:
                bad=derivative_check(a[::-1])
                widths[k]["singular_Aprime"]+=pop(bad)
                if bad.any() and "first_singular" not in widths[k]:
                    h=int(np.flatnonzero(bad)[0])
                    widths[k]["first_singular"]=pos+int(np.flatnonzero(sel)[h])
            wp[k].update(j.canonical_bytes(np.vstack((a,b,t,d,q))))
        assert wp[k].digest()==wh[k].digest()
        widths[k]['ABTDQ_sha']=wh[k].hexdigest()
    assert sum(r['drop'] for r in tab.values())==pop(ctl)-pop(lev==35)
    assert (weight>=lev[:NW]).all()
    gaps=lev[:NW]!=weight
    trouble[:NW]|=gaps
    trouble[:NW:379]=True
    trouble[NW:]=True
    idx=np.flatnonzero(trouble)
    report=dict(rows=N,weighted=NW,historical=14,directed=664,
                S_sha=j.sha(np.ascontiguousarray(tape[:,:70])),
                initial_level= np.bincount(lev,minlength=36).tolist(),
                weighted_with_gap=pop(gaps),joins=tab,windows=widths,
                drops=sum(r['drop'] for r in tab.values()),
                stale_packet_nonzero_HMR=sum(r['stale_HMR_nonzero'] for r in tab.values()),
                witnesses=first,reference_disagreements=0)
    print("CENSUS",len(idx),pop(ctl),report['drops'],report['stale_packet_nonzero_HMR'],flush=True)
    return ctl,raw,idx,weight,report

def gates(S,ctrl,expected):
    """Independent harness for the old supplied-control prefix only."""
    s=pa.g.ExactGateSim(pack(np.vstack((np.ones((1,len(S)),np.uint16),S.T)))+[bitvec(ctrl)],len(S),36,853)
    before=s.v.copy()
    _,steps=wire_layout()
    core=combined.Combined(False)
    packet=None
    for k in range(9):
        packet=core.advance(s,steps,k,packet,False,9)
        assert s.live==865 and not s.hmr_targets and not s.hmr_paid
        assert s.v[852]==before[852] and s.v[228:852]==before[228:852]
    # Read the actual gates. Hand the 19 words to the independent word audit.
    head=np.zeros_like(expected)
    for i,p in enumerate(s.v[:228]):
        bits=np.unpackbits(np.frombuffer(p.to_bytes((len(S)+7)//8,'little'),np.uint8),bitorder='little',count=len(S))
        head[:,i//12]^=bits.astype(np.uint16)<<(i%12)
    eq(head,expected)
    lead=steps[9][0][0]
    assert [s.v[i] for i in packet]==pack((I[head[:,lead[0]//12]]*ctrl)[None,:])
    clear(s,lead,packet)
    s.check_clean()
    f=s.t_count()
    h=s.next_mid
    assert not s.phase and not s.hmr_paid and s.v[228:853]==before[228:853]
    # External phase probe, not the Chien circuit. Includes data on both branches.
    phase=0
    for r in range(0,852,11):
        phase ^= s.v[r]
        s.z_ext(r,s.one)
    assert phase and phase==s.phase
    packet=make(s,lead)
    for k in reversed(range(9)):
        packet=core.advance(s,steps,k,packet,True,9)
        assert s.v[852]==before[852] and not s.hmr_targets and not s.hmr_paid
    assert packet is None and s.v==before and s.phase==phase
    s.check_clean()
    assert s.hmr_checked_lanes==s.next_mid*len(S) and s.peak==889
    print("PREFIX",f,s.t_count()-f,s.hmr_checked_lanes,flush=True)
    return head,dict(rows=len(S),supplied_active=pop(ctrl),off=pop(~ctrl),peak_Q=s.peak,
                     forward_T=f,reverse_T=s.t_count()-f,HMR_forward=h,HMR_reverse=s.next_mid-h,
                     signs=s.hmr_checked_lanes,phase_probe_ones=phase.bit_count(),failed_values=0,
                     failed_HMR=0,failed_control=0,failed_phase_probe=0,dirty_scratch=0,
                     head19_sha=j.sha(head))

def roll(z,level,k):
    """Pack k-m guaranteed initial zeros of e in front of the scale."""
    out=z.copy()
    for m,sel in j.groups(level):
        h=k-m
        assert 0<=h<=k and not z[1+2*m:1+2*m+h,sel].any()
        if h:out[:1+2*m+h,sel]=np.roll(z[:1+2*m+h,sel],h,axis=0)
    return out

def unroll(out,k):
    """No degree argument, selector, quotient tape or input history."""
    h=j.first(out[:k+1])
    assert (h<=k).all()
    level=k-h
    z=out.copy()
    for m,sel in j.groups(level):
        d=k-m
        if d:z[:1+2*m+d,sel]=np.roll(out[:1+2*m+d,sel],-d,axis=0)
    assert z[0].all()
    return z,level

def certified_pair():
    """Two legal period-63 moment sequences. Recover the weights by a
    finite Fourier sum on that odd-order subgroup, then regenerate all S.
    """
    S=j.blank(70,2)
    S[[17,35,44,53],0]=1
    S[[8,35,44,53],1]=1
    x=j.p.E[65*np.arange(63)]
    assert len(set(map(int,x)))==63
    w=eval_poly(S[:63][...,None],I[x])
    assert w.shape==(2,63)
    eq(np.count_nonzero(w,axis=1),np.array([27,27]))
    out=[]
    for i in range(2):
        nz=w[i]!=0
        e=mul(w[i,nz],I[x[nz]])
        assert e.all()
        out.append(dict(impulses=np.flatnonzero(S[:,i]).tolist(),positions=x[nz].tolist(),labels=e.tolist()))
        h=e.copy()
        for row in S:
            h=mul(h,x[nz])
            assert int(np.bitwise_xor.reduce(h))==row[i]
    z=np.vstack((j.homogeneous(2),S))
    level=np.zeros(2,np.int32)
    advance(z,level,0,9,False,Counter())
    collision={}
    for k in range(9,20,2):
        if k<19:
            eq(level,np.array([0,9]))
            eq(z[:,0],z[:,1])
            y=roll(z,level,k)
            assert not np.array_equal(y[:,0],y[:,1])
            back,m=unroll(y,k)
            eq(back,z);eq(m,level)
            collision[k]=[int(i) for i in np.flatnonzero(z[:,0])]
        else:
            assert not np.array_equal(z[:,0],z[:,1])
            break
        transfer(z,level,k,False,Counter())
        advance(z,level,k,k+2,False,Counter())
    eq(level,np.array([18,9]))
    print("COLLISION",collision,level,flush=True)
    return S,dict(two_valid_inputs=out,common_control=0,common_packet=0,
                  identical_word_frames=collision,ambiguous_degrees=[0,9],after19=level.tolist())


def initial(raw,c):
    """From the real physical wire layout to the logical, tagged frame."""
    m=9*c.astype(np.int32)
    z=raw.copy()
    p=at_cut(9)
    z[:,c]=j.ag.encode(raw[p[:10]][:,c],raw[p[10:]][:,c],raw[19:,c])
    stats=Counter(jump_1=pop(c)*9)
    w=z[:,~c]
    v=m[~c]
    advance(w,v,0,9,False,stats)
    z[:,~c]=w
    m[~c]=v
    return roll(z,m,9),stats

def uninitial(tag):
    z,m=unroll(tag,9)
    # Detect a jump even on paths that happen to land exactly at degree nine.
    ids=np.flatnonzero(m==9)
    d,b,_=j.ag.decode(z[:19,ids],9)
    for k in range(9,0,-1):
        good=b[0]!=0
        ids=ids[good]
        d,b=d[:,good],b[:,good]
        L=mul(d[0],I[b[0]])
        M=mul(d[1]^(mul(b[1],L) if k>1 else 0),I[b[0]])
        r=d.copy()
        r[:-1]^=mul(b,L)
        r[1:]^=mul(b,M)
        assert not r[:2].any()
        d,b=b,r[2:]
    assert (d==1).all()
    c=np.zeros(len(m),bool)
    c[ids]=True
    a,b,_=j.ag.decode(z[:,ids],9)
    z[np.ix_(at_cut(9),ids)]=np.vstack((a,b))
    w=z[:,~c]
    v=m[~c]
    advance(w,v,0,9,True,Counter())
    assert not v.any() and (w[0]==1).all()
    z[:,~c]=w
    return z,c

def check_boundary(tag,k,S):
    """Checks only. No path computation may use S here."""
    z,m=unroll(tag,k)
    eq(roll(z,m,k),tag)
    eq(z[2*k+1:],S[2*k:])
    for d,sel in j.groups(m):
        a,b,e=j.ag.decode(z[:2*k+1,sel],d)
        assert a[0].all() and not e[:k-d].any()
        if d:
            assert b.any(axis=0).all()
        if len(e):
            w=S[:,sel]
            eq(e,np.stack([coeff(a,w,i) for i in range(2*d,2*k)]))
    return z,m

def forward_join(tag,k):
    z,m=unroll(tag,k)
    r=Counter()
    transfer(z,m,k,False,r)
    test_only=z[2*k+1:2*k+5].copy()
    advance(z,m,k,k+2,False,r)
    return roll(z,m,k+2),r,test_only

def backward_join(tag,k):
    z,m=unroll(tag,k+2)
    advance(z,m,k,k+2,True,Counter())
    transfer(z,m,k,True,Counter())
    return roll(z,m,k)

def reverse_from_DK(out):
    z=recover(out)
    tag=roll(z,detect(out[:36]),35)
    ref={35:hashed(tag)}
    for k in reversed(CUTS):
        tag=backward_join(tag,k)
        ref[k]=hashed(tag)
    raw,c=uninitial(tag)
    return raw,c,ref

def phase_checks(out,S,idx):
    """Word-level scan and audit for arbitrary syndrome-mask gauges.
    Includes a separate reconstruction of all 70 moments from Chien values.
    """
    D,K=out[:36],out[36:]
    n=out.shape[1]
    ALL=np.arange(4096,dtype=np.int32)
    for i,f in enumerate(F):
        assert len(f)==36-i and f[-1,0]==1 and eval_poly(f,ALL[1:]).all()
        assert bool(f[0,0])==bool(i%2)
        if i>=2:assert not j.stress.divide(F[i-2],f)[1].any()
    assert len(SCAN)==4026 and set(SCAN)==set(range(1,4096))-set(FULL[1:70])
    U=j.poly(j.p.v.U)
    P2=j.lift(j.sq(K76()))
    W=j.prod(U,P2)
    factor=eval_poly(W,ALL)
    scan=np.array(SCAN,np.int32)
    assert factor[scan].all()
    # Independent carryless multiplication checks on all 12 columns, all scan points.
    cols=mul(1<<np.arange(12)[:,None],factor[scan])
    trans=j.blank(12,len(scan))
    for point,v in enumerate(factor[scan]):
        for i in range(12):
            col=trace_plan.mul(1<<i,int(v))
            for bit in trace_plan.bits(col):trans[bit,point]|=1<<i
    for bit in range(12):
        eq((cols>>bit)&1,(trans[bit]>>np.arange(12)[:,None])&1)
    # The archived dynamic shortening uses zero/nonzero residual masks.
    # Every old public relation must cancel for degree <= 105.
    emits,closes,checks=plan()
    acc=np.zeros((14,106),np.int32)
    powers=np.ones((106,len(scan)),np.int32)
    for h in range(1,106):powers[h]=mul(powers[h-1],scan)
    for i,(add,slot) in enumerate(zip(emits,closes)):
        if slot>=0:
            eq(acc[slot],powers[:,i])
            acc[slot]=0
        for bit in trace_plan.bits(add):acc[bit]^=powers[:,i]
    assert not acc.any()
    # A separate oracle for the retained #76 numerator, on common rows only.
    hits=idx[idx<102414]
    ref=native()[hits].T.astype(np.int32)
    d=mul(D[:,:len(hits)],I[D[35,:len(hits)]])
    eq(mul(d,ref[35]),ref[:36])
    carrier=j.stress.divide(j.prod(W,K[:,:len(hits)]),d)[1]
    lhs=j.prod(j.lift(ref[1:36:2]),carrier)
    rhs=j.prod(P2,ref[36:])
    eq(j.stress.divide(lhs,d)[1],j.stress.divide(rhs,d)[1])
    deg=detect(D)
    # Nonzero field points only, independently of the archive's omission convention.
    X=j.blank(35,n)
    for start in range(0,n,128):
        p=D[:,start:start+128]
        roots=eval_poly(p,ALL[1:,None])==0
        eq(roots.sum(axis=0),deg[start:start+len(p[0])])
        for h,row in enumerate(roots.T):
            X[:deg[start+h],start+h]=1+np.flatnonzero(row)
    nz=X!=0
    w=eval_poly(K,X)*nz
    assert w[nz].all()
    e=mul(w,I[X])
    u=w
    for moment in S:
        eq(np.bitwise_xor.reduce(u,axis=0),moment)
        u=mul(X,u)
    # Reject the substitution F*(A' B)^-1: this would multiply weights by F(x).
    wrong=0
    for k,sub in j.groups(deg):
        wrong+=pop((eval_poly(F[k],X[:,sub])!=1)&nz[:,sub])
    # Tr(beta_x e_x) with beta_x=x*(G(x)+r_x), deg G<69, r_x=0 on the
    # omitted points. This spans all masks by interpolation. Two dense and
    # two sparse tests, including a real distinguishing mask for the pair.
    tr=ALL.copy()
    a=tr.copy()
    for _ in range(11):
        a=j.sq(a)
        tr^=a
    assert (tr<2).all() and tr.sum()==2048
    rng=np.random.default_rng(763508)
    tests=[]
    for _ in range(2):
        residual=j.blank(4096,1)[:,0]
        residual[scan]=rng.integers(0,4096,len(scan),dtype=np.int32)
        tests.append((rng.integers(0,4096,(69,1),dtype=np.int32),residual))
    pivot=np.zeros(4096,np.int32)
    pivot[FULL[70]]=1
    tests.append((j.blank(69,1),pivot))
    # idx covers all the data rows before the two constructed witnesses.
    assert n==len(idx)+2
    xi=next(int(t) for t in X[:,-2] if t and t not in X[:,-1])
    value=int(w[np.flatnonzero(X[:,-2]==xi)[0],-2])
    one=np.zeros(4096,np.int32)
    one[xi]=int(np.flatnonzero(tr[mul(ALL,value)])[0])
    # Both supports are in GF(64)*, entirely omitted in the native order.
    # A singleton mask therefore needs the input phase as well as the scan.
    assert xi in FULL[1:70]
    g=j.homogeneous(1)
    for t in FULL[1:70]:
        if t!=xi:g=j.prod(g,j.poly([t,1]))
    g=mul(g,mul(one[xi],I[eval_poly(g,xi)]))
    residual=one^eval_poly(g,ALL)
    residual[0]=0
    assert not residual[list(FULL[1:70])].any()
    tests.append((g,residual))
    def parity(x):return np.bitwise_xor.reduce(tr[x],axis=0)
    counts=[]
    for g,r in tests:
        beta=mul(ALL,eval_poly(g,ALL)^r)
        old=mul(r,I[factor])
        assert (r!=0).tolist()==(old!=0).tolist()
        original=parity(mul(beta[X],e))
        global_sign=parity(mul(g,S[:69]))
        new=parity(mul(r[X],w))
        archived=parity(mul(old[X],mul(factor[X],w)))
        eq(original,global_sign^new)
        eq(archived,new)
        counts.append(dict(ones=pop(original),errors_if_input_gauge_omitted=pop(global_sign),
                           changes_without_retuning=pop(new^parity(mul(old[X],w)))))
    eq(original[-2:],np.array([1,0]))
    return dict(word_rows=n,root_tests=n*4095,distinct_nonzero_roots=pop(nz),
                zero_payloads_on_real_roots=0,all_moments_recovered_errors=0,
                roots_in_omitted_set=pop(np.isin(X,FULL[1:70])),
                wrong_roots_using_Aprime_instead_of_Dprime=wrong,
                native_DN_agreements=len(hits),native_K76_sha=hashed(carrier),
                verified_pad_evaluations=len(F)*4095,mask_basis_pairs=len(scan)*144,
                public_trace_checks=len(checks),public_powers_checked=106,
                phase_masks=counts,phase_errors=0,
                distinguishing_mask=dict(x=xi,trace_multiplier_on_w=int(one[xi]),
                                         phases=original[-2:].tolist(),scan_only=new[-2:].tolist(),
                                         input_correction=global_sign[-2:].tolist()))

def word_suite(tape,flag,head,idx,weight,pair):
    S=np.column_stack((tape[idx,:70].T.astype(np.int32),pair))
    n=S.shape[1]
    raw=np.vstack((j.homogeneous(n),S))
    raw[:19,:len(idx)]=head[idx].T
    c=np.r_[flag[idx],False,False]
    tag,stats=initial(raw,c)
    tags={9:hashed(tag)}
    counts={}
    for k in CUTS:
        z,m=check_boundary(tag,k,S)
        # Compare *after* forward_join has consumed only the tagged state.
        tag,r,buf=forward_join(tag,k)
        stats.update(r)
        tags[k+2]=hashed(tag)
        for t,sub in j.groups(m):
            a,_,_=j.ag.decode(z[:2*k+1,sub],t)
            W=S[:,sub]
            eq(buf[:,sub],np.stack([coeff(a,W,2*k+i) for i in range(4)]))
        u=1+2*k
        simple=np.max(np.where((z[1:u:2]|z[2:u:2])!=0,np.arange(1,k+1)[:,None],0),axis=0)
        counts[k]=dict(partial=pop(m<k),wrong_last_pair_on_data=pop(simple[:-2]!=m[:-2]),
                       dormant_with_live_residue=pop((m<k)&(simple!=m)),
                       nonunit_advances_in_next_block=sum(v for key,v in r.items() if key.startswith("jump_") and key!="jump_1"))
    z,deg=check_boundary(tag,35,S)
    eq(deg,j.degree_code(z[1:]))
    nw=pop(idx<NW)
    eq(deg[:nw],weight[idx[:nw]])
    assert (deg[-2:]==27).all()
    out=emit(z)
    eq(deg,detect(out[:36]))
    eq(out[35],z[0])
    assert len(np.unique(deg))==36
    print("WORDS",n,stats['joins'],stats['partial'],stats['defective'],flush=True)
    # Inverse does not receive degree, c, input moments, path tape or witnesses.
    decoded,recovered,back=reverse_from_DK(out)
    assert back==tags
    eq(decoded,raw)
    eq(recovered,c)
    checks=phase_checks(out,S,idx)
    print("INVERSE AND PHASE",checks['root_tests'],checks['phase_errors'],flush=True)
    return dict(scope="Word joins, terminal and inverse. All directed and historical, weighted gaps, active z-lead losses, every 379th weighted and two witnesses.",
                sampled_from_tape=len(idx),weighted=nw,tape_indices_sha=j.sha(idx.astype('<u4')),
                synthetic=2,total=n,joins_each_way=stats["joins"],partial=stats['partial'],
                leading_defects=stats['defective'],cuts=counts,
                jumps={int(k[5:]):v for k,v in stats.items() if k.startswith('jump_')},
                degree_hist=np.bincount(deg,minlength=36).tolist(),cut_sha=tags,
                D_K_sha=hashed(out),inverse_head_errors=0,inverse_control_errors=0,
                disagreement_last_pair_data=sum(r['wrong_last_pair_on_data'] for r in counts.values()),
                phase=checks,gates=None,HMR=None,global_Q=None)

def deliver(census,prefix,route,witness):
    missing=["Coherent computation and erasure of the degree, selectors and layout rotations",
             "Controlled packet update at each changed seam, B/R exchange and all skip paths",
             "Physical terminal, adaptive Chien mask integration, whole-circuit phase, HMR, T and Q"]
    projection=dict(build=False,net_saving=None,new_score=None,gate_T=None,HMR=None,global_Q=None,
                    repair="Rotate the k-m guaranteed initial residual zeros to the front. Verified on words only.",
                    missing=missing)
    paths=[j.HERE6/'tmp'/'tape.npy',j.OLD/'tmp'/'S.npy',
           j.HERE7/'chair'/'combined.py',j.HERE6/'chair'/'path35.py',
           j.HERE6/'chair'/'recent.py',j.HERE6/'chair'/'involution.py',
           j.HERE6.parent/'source76'/'trace_plan.py',HERE.parent/'eight.py',HERE/'check.py']
    pin={p.relative_to(j.HERE6.parent).as_posix():j.digest(p) for p in paths}
    verified=dict(scope="Exact prefix gates with supplied c9. Full regular oracle. Selected continuous word test and collision.",
                  files_sha256=pin,regular_oracle=census,closed_prefix=prefix,word_route=route,
                  noninjective_if_degree_dropped=witness,global_Q=None,global_HMR=None,global_T=None)
    receipt=dict(VERIFIED=verified,PROJECTED=projection)
    v=dict(prefix_rows=N,prefix_T=prefix["forward_T"]+prefix["reverse_T"],prefix_Q=prefix["peak_Q"],
           sign_checks=prefix["signs"],drop_count=census["drops"],
           stale_packet_HMR_risk=census["stale_packet_nonzero_HMR"],
           identical_frames=list(witness["identical_word_frames"]),degrees=[0,9],
           collision_weights=[27,27],after19=witness["after19"],
           sampled=route["sampled_from_tape"],additional=2,word_joins_each_way=route["joins_each_way"],
           last_pair_misreads=route["disagreement_last_pair_data"],word_inverse_errors=0,
           mask_basis_pairs=route["phase"]["mask_basis_pairs"],phase_errors_on_words=0)
    hand=dict(track="max_audit",scope="0-9 gates, all 13 joins, packet, degree ambiguity and repair, exceptions, terminal, Chien and inverse",
              verified=v,projected=projection,missing=missing,build=False,net_saving=None)
    for name,obj in [("receipt.json",receipt),("handoff.json",hand)]:
        path=HERE/name
        text=json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+"\n"
        if '--replay' in sys.argv:assert path.read_text(encoding="utf-8")==text
        else:path.write_text(text,encoding="utf-8")
    print("VERIFIED",json.dumps(v),flush=True)

if __name__=="__main__":
    pair,witness=certified_pair()
    tape=j.data6()
    flag,expected,idx,weight,report=census(tape)
    head,prefix=gates(tape[:,:70],flag,expected)
    route=word_suite(tape,flag,head,idx,weight,pair)
    deliver(report,prefix,route,witness)
