# SPDX-License-Identifier: Apache-2.0
"""Only the structured [4095,4025,71] RS benchmark. Terminal word audit.
Uses read-only local reference formulas, never an archived main or writer.
The simultaneous quotient transpose and the separate-interface bound are
tested independently. A batch selector is not a physical control circuit.
"""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import six as j
from core import data, K76
from cross import s3
from trace_plan import SCAN
import hashlib, json, math

np, mul, I, eq = j.np, j.mul, j.I, j.eq
HERE = Path(__file__).resolve().parent
LAB = HERE.parents[1]
F = [j.poly(j.p.pad(i)) for i in range(36)]
U = j.poly(j.p.v.U)
P2 = j.lift(j.sq(K76()))
N = 35
def hs():
    return hashlib.sha256()
def upd(h,a):
    h.update(j.canonical_bytes(a))
def same(a,b):
    return int(np.count_nonzero((a==b).all(axis=0)))
def mod(a,b):
    return j.stress.divide(a,b)[1]

def bound():
    """Exact cardinality bound. Row elimination groups the affine constraints
    by the first pair of coordinates they touch. Counts never use floating point."""
    q=4096
    m=q-1
    # Character sums over nonzero weight and reciprocal. The elementary
    # second-moment argument in REPORT bounds the square of the absolute sum.
    bias=math.isqrt(m+math.isqrt(m*(q*q-4)))
    cell=[]
    for h in range(25):
        via_char=(m+((1<<h)-1)*bias)//(1<<h)
        # Each unordered pair has a different nonzero XOR in the affine direction.
        via_pairs=(1+math.isqrt(1+8*((1<<(24-h))-1)))//2
        cell.append(min(m,via_char,via_pairs))
    assert cell[0]==m and cell[-1]==1
    dp=[(1,())]
    for _ in range(N):
        dp=[max((dp[r-h][0]*cell[h],dp[r-h][1]+(h,))
                for h in range(max(0,r-len(dp)+1),min(r,24)+1))
            for r in range(len(dp)+24)]
    assert len(dp)==841 and all(x[0]>=y[0] for x,y in zip(dp,dp[1:]))
    # Every chosen fixed set of 35 active positions admits these many choices
    # of nonzero weights with all Hankel pivots. Then freeze both scalar leads.
    regular=(m-sum(range(1,N)))*m**(N-1)
    result={}
    for ns,key in [(2,'any_output_scale'),(1,'same_or_fixed_scale')]:
        size=regular//m**ns
        r=max(i for i,row in enumerate(dp) if row[0]>=size)
        rank=840-r
        result[key]=dict(fixed_slice_min_cases=str(size),max_codimension=r,
            upper_at_next=str(dp[r+1][0]),extremizer_at_next=list(dp[r+1][1]),
            min_joint_rank=rank,free_other_bits=37,min_each=rank-420-37,
            min_both=2*(rank-420-37))
        assert dp[r+1][0]<size<=dp[r][0]
    assert result['any_output_scale']['min_both']>636.459
    return dict(nonzero_character_bound=bias,single_pair_caps=cell,
                ordinary_weight_tuples_min=str(regular),**result)

def budget(proof):
    old=j.rec5('stress')
    scenario=old['PROJECTED']['scenarios']['with_access_proxy']
    edges=j.read(LAB/'free_width_arch_03'/'astra_gauge'/'receipt.json')['VERIFIED']['physical_unscale']
    fee=edges['forward_T']+edges['return_T']
    assert fee==6084 and edges['peak_Q']==882
    rows=old['VERIFIED']['rows_and_three_joins']
    ports=2*sum(84*(i+5)+222 for i in range(7,35,2))
    proxy=2*sum(24*(i-1) for i in range(7,35,2))
    raw=rows+ports+proxy
    assert (rows,ports,proxy,raw)==(96714,65016,12768,174498)
    assert raw+fee==scenario['front_T'] and abs(j.score6(raw+fee)-scenario['score_B'])<1e-10
    # Even just the two low rows updated by the ordinary Euclidean transpose,
    # charged separately and generously at one multiplication per output.
    lows=sum((N-k-1)+k for k in range(N))
    assert lows==1190
    # Component prices from the separate A -> B, U -> V cell model.
    def low(t):return t+min(1,t-1) if t else 0
    def head(t):return 2+min(t,1)
    cell=sum(132+42*(low(i)+low(34-i)+head(i)+head(34-i)) for i in range(35))
    def price(x):return dict(exit_both_T=x,front_T=raw+x,conditional_B=j.score6(raw+x))
    return dict(build=False,net_saving=None,complete_Q=None,complete_T=None,
        HMR=None,new_score=None,
        rows_plus_3_joins_T=rows,ports_T=ports,access_proxy_T=proxy,
        old_normalization_T=fee,base_excluding_exit_T=raw,
        reused_S3_T=j.S3,reused_Chien_T=j.COST,
        old_incomplete=price(fee),even_free_exit=price(0),
        room_exclusive_T={str(g):dict(replacement_exit=j.room6(g)-raw,
            beyond_old=j.room6(g)-raw-fee,
            replacement_exit_and_S3=j.room6(g)-raw+j.S3,
            replacement_exit_S3_and_scan=j.room6(g)-raw+j.S3+j.COST)
            for g in (290,295,300)},
        separate_any_scale_bound=price(proof['any_output_scale']['min_both']),
        separate_same_scale_bound=price(proof['same_or_fixed_scale']['min_both']),
        no_skip_cell_model=dict(low_outputs_M_each=lows,low_only=price(84*lows),
                                old_separate_cell_tariff=price(2*cell)),
        warning='Conditional arithmetic at 889 Q. A priced exit replaces the entire 6084 T once. No global T or width inferred.')

def finish_raw(v):
    """Fixture assembly only. Use reference ordinary tape up to first gap or stop.
    For the first gap, restore its residual from S on the TEST side of the cut."""
    s,l=v['S'],v['level']
    n=s.shape[1]
    z=j.blank(71,n)
    a=j.homogeneous(n)
    b=a[:0]
    for k in range(36):
        ids=np.flatnonzero(l==k)
        if len(ids):
            d=a[:,ids]
            z[:2*k+1,ids]=j.ag.encode(d,b[:,ids],d[:0])
            if k<35:
                seq=s[:,ids]
                e=np.stack([np.bitwise_xor.reduce(mul(d,seq[i-k:i+1][::-1]),axis=0)
                            for i in range(2*k,70)])
                z[2*k+1:,ids]=e
                assert not e[0].any()
        if k==35:break
        f=v['f'][k]
        nxt=j.blank(k+2,n)
        nxt[:-1]=mul(a,f[0])
        nxt[1:]^=mul(a,f[1])
        if k:nxt[2:]^=b
        a,b=nxt,a
    level=l.copy()
    for i in range(35):
        ids=np.flatnonzero(level==i)
        if not len(ids):continue
        far=z[2*i+1:,ids].any(axis=0)
        if not far.any():continue
        ids=ids[far]
        d,q,e=j.ag.decode(z[:,ids],i)
        for t,sel in j.groups(j.first(e)):
            h=t+1
            assert h<=35-i
            z[:,ids[sel]]=j.ag.encode(*j.ag.forward(d[:,sel],q[:,sel],e[:,sel],h))
            level[ids[sel]]+=h
    eq(j.degree_code(z[1:]),level)
    return z,level

def slots():
    # Physical labels only, reduced from rows35.wire_layout.
    d,b=[0],[]
    out=[]
    for k in range(36):
        out.append((d,b,[d[0]]+[x for pair in zip(d[1:],b) for x in pair]))
        d,b=[2*k+1,2*k+2]+b,d
    return out
SLOTS=slots()
def physical(raw,level,v):
    """Check all no-skip port values, including the occupied c=0 branch."""
    live=level==v['level']
    w=np.vstack((j.homogeneous(len(level)),v['S']))
    marked=np.where(live,level,-1)
    for k in np.unique(marked):
        if k<0:continue
        ids=np.flatnonzero(marked==k)
        p=SLOTS[k][2]
        w[np.ix_(p,ids)]=raw[:len(p),ids]
        w[len(p):,ids]=0
    # No true degree is used to align the two lists. A single conditional swap
    # of 35 pairs suffices if no skip and the parity of the last occupied pair is supplied.
    ids=np.flatnonzero(live)
    h=j.degree_code(w[1:,ids])
    eq(h,level[ids])
    left=w[SLOTS[-1][0][::-1]][:,ids]
    right=w[SLOTS[-1][1][::-1]][:,ids]
    even=h%2==0
    left[:35,even],right[:,even]=right[:,even].copy(),left[:35,even].copy()
    for k,sub in j.groups(h):
        a,b,r=j.ag.decode(raw[:,ids[sub]],k)
        assert not r.any()
        eq(left[:,sub],j.cut(a[::-1],36))
        eq(right[:,sub],j.cut(b[::-1],35))
    return w,marked

def transpose(a,b,seed):
    """No moment, degree history, inverse scale or pivot tape.
    Keep the raw (not individually monic) factors on both sides.
    Returns the actual, non-renormalized last remainder on the left."""
    n=a.shape[1]
    u=np.broadcast_to(seed,(len(seed),n))
    todo=[(np.arange(n),a,b,u,j.blank(len(u)-1,n))]
    while todo:
        ix,a,b,u,v=todo.pop()
        assert len(a)+len(u)==37 and len(a)==len(b)+1 and len(u)==len(v)+1
        if not len(b) or not b.any():
            yield ix,a,u,v
            continue
        if b[-1].all():
            it=[(len(b)-1,slice(None))]
        else:
            it=j.groups(j.degree(b))
        for m,sel in it:
            x=a[:,sel]
            g=u[:,sel]
            y=v[:,sel]
            if m<0:
                yield ix[sel],x,g,y
                continue
            z=b[:m+1,sel]
            f,r=j.divide_one(x,z)
            new=j.prod(f,g)
            new[:len(y)]^=y
            todo.append((ix[sel],z,r,new,j.cut(g,len(new)-1)))

def to_s3(raw):
    """Only the 71-word logical terminal frame is supplied."""
    size=raw.shape[1]
    dest=j.blank(71,size)
    k=j.degree_code(raw[1:])
    for m,sel in j.groups(k):
        a,b,r=j.ag.decode(raw[:,sel],m)
        assert not r.any()
        ids=np.arange(size)[sel]
        for ix,end,u,v in transpose(a[::-1],b[::-1],F[m]):
            assert len(end)==1 and (end==1).all()
            dest[:,ids[ix]]=np.vstack((u,v))
    assert dest[35].all()
    return dest

def from_s3(dest):
    """Only the two scaled, squarefree-padded polynomials. Recover k from the gcd."""
    z=j.blank(71,dest.shape[1])
    for ix,end,u,v in transpose(dest[:36],dest[36:],F[35]):
        k=len(v)
        eq(end,np.broadcast_to(F[k],end.shape))
        z[:2*k+1,ix]=j.ag.encode(u[::-1],v[::-1],u[:0])
    return z

def carrier(dest):
    """The local S3 word identity, with no U absorbed in the numerator."""
    l=j.S[dest[:36]]
    h,y=s3.entry(l,j.S[dest[36:]])
    dual,gaps=s3.getdual(l)
    s=s3.series(l[1::2],dual[1::2],33)
    return j.sq(s3.pack(l,h,s3.hankel(s,y))),gaps

def rank(x):
    basis={}
    for row in (x^x[:,:1]).T.astype('<u2'):
        v=int.from_bytes(row.tobytes(),'little')
        while v:
            t=v.bit_length()
            if t not in basis:
                basis[t]=v
                break
            v^=basis[t]
    return len(basis)

def fixed_case():
    """Additional legal full-degree no-gap inputs at the SAME scaled locator.
    Scaling all 35 weights by the old leading coefficient makes that lead one."""
    roots=np.array(SCAN[:35],np.int32)
    assert len(set(map(int,roots)))==35 and roots.all()
    weights=np.random.default_rng(763506).integers(1,4096,(35,1200),dtype=np.int32)
    def run(w):
        s=j.blank(70,w.shape[1])
        e=w
        for i in range(70):
            s[i]=np.bitwise_xor.reduce(e,axis=0)
            e=mul(e,roots[:,None])
        d=j.homogeneous(s.shape[1])
        q=d[:0]
        ids=np.arange(s.shape[1])
        for i in range(35):
            good=s[0]!=0
            ids=ids[good]
            d,q,s=j.ag.forward(d[:,good],q[:,good],s[:,good],1)
        return d,q,ids
    d,_,idx=run(weights)
    assert len(idx)>=1024
    w=mul(weights[:,idx[:1024]],d[0,:1024])
    a,b,success=run(w)
    assert len(success)==1024 and (a[0]==1).all() and (a==a[:,:1]).all()
    assert not j.p.s3(a[::-1,:1],j.collections.Counter()).any()
    z=j.ag.encode(a,b,a[:0])
    end=to_s3(z)
    eq(end[:36],a[::-1])
    eq(from_s3(end),z)
    def ev(z):
        acc=np.zeros_like(w)
        for row in z[::-1]:acc=mul(acc,roots[:,None])^row
        return acc
    assert not ev(a[::-1]).any()
    nv=ev(end[36:])
    assert (mul(nv,ev(b[::-1]))==1).all()
    eq(nv,mul(ev(j.lift(a[::-1][1::2])),w))
    r=rank(np.vstack((b,end[36:])))
    assert r==840
    return dict(cases=1024,roots=roots.tolist(),t=1,rank_B_and_scaled_N=r,
                exact_same_output_scale_min_each_if_37_free=r-420-37,
                input_sha=j.sha(w.T.astype('<u2')),raw_sha=j.sha(z.T.astype('<u2')),
                output_sha=j.sha(end.T.astype('<u2')))

def collision():
    # Two real weight-two inputs, with equal (k,t,A(x),B(x)) at the same
    # active point, but different w_x. This is stronger than a wrong mask.
    x=int(SCAN[0])
    l=np.array([2,4],np.int32)
    z=j.S[I[mul(l,l^1)]]
    assert (z!=x).all() and (z!=0).all() and z[0]!=z[1]
    total=mul(l,z)
    roots=np.stack([np.full_like(l,x),z^x])
    weights=mul(total,np.stack([l^1,l]))
    u=weights
    s=j.blank(70,2)
    for i in range(70):
        s[i]=u[0]^u[1]
        u=mul(u,roots)
    a=j.homogeneous(2)
    a,b,e=j.ag.forward(a,a[:0],s,1)
    a,b,e=j.ag.forward(a,b,e,1)
    assert not e.any() and (a[0]==1).all()
    assert not (mul(a[0],j.sq(x))^mul(a[1],x)^a[2]).any()
    assert ((mul(b[0],x)^b[1])==1).all()
    assert (mul(a[1],weights[0])==1).all()
    delta=int(weights[0,0]^weights[0,1])
    mask=delta&-delta
    assert mask>0
    return dict(x=x,other_roots=roots[1].tolist(),w_x=weights[0].tolist(),
             w_other=weights[1].tolist(),bit_mask_on_w=mask,local=[2,1,0,1])

def validate():
    native=data()
    v5=j.rec5('raw35')['VERIFIED']['cohorts']
    phys=j.rec5('absorbing')['VERIFIED']
    expected_K=j.read(LAB/'free_width_arch_01'/'receipts'/'cross.json')['VERIFIED']['local']['K76_sha']
    ph=hs()
    dg=hs()
    kn=hs()
    results={}
    for name in ('weighted','historical','directed'):
        stats=j.collections.Counter()
        hashes={k:hs() for k in ('input','final_DQ_sha','retained_scale','gauge_normal',
                                'raw','scaled_padded_AC','carrier_without_U')}
        hist=np.zeros(36,np.int64)
        for pos,v in j.batches6(name,size=4096):
            s=v['S']
            raw,k=finish_raw(v)
            norm=j.ag.unscale(raw)
            eq(raw,j.ag.unscale(norm,True))
            frame,mark=physical(raw,k,v)
            upd(ph,frame)
            dg.update(mark.astype('<i2').tobytes())
            good=mark>=0
            stats['rows']+=len(k)
            stats['gap']+=j.pop(~good)
            stats['full']+=j.pop(mark==35)
            stats['even_no_gap']+=j.pop(good&(k%2==0))
            stats['t_not_one']+=j.pop(raw[0]!=1)
            stats['X_power_padding_repeated']+=j.pop(k<=33)
            stats['fixed_full_lead_differs_from_t_no_gap']+=j.pop(good&(frame[69]!=raw[0]))
            hist+=np.bincount(k,minlength=36)
            # Both calls have precisely one input with 71 words per case.
            out=to_s3(raw)
            eq(from_s3(out),raw)
            eq(out[35],raw[0])
            eq(j.ag.solve(j.cut(out[36:][::-1],70),out[:36][::-1],70),s)
            # Explicitly test the two wrong plug-ins and CB = 1 (mod A).
            for m,sel in j.groups(k):
                if not m:continue
                a,b,r=j.ag.decode(raw[:,sel],m)
                assert not r.any()
                d=mul(a[::-1],I[a[0]])
                q=mul(b[::-1],a[0])
                if m<35:
                    c,rem=j.stress.divide(out[36:,sel],F[m])
                    assert not rem.any()
                    eq(out[:36,sel],j.prod(F[m],a[::-1]))
                else:
                    c=out[36:,sel]
                    eq(out[:36,sel],a[::-1])
                unit=mod(j.prod(c,b[::-1]),d)
                assert (unit[0]==1).all() and not unit[1:].any()
                stats['nonempty']+=d.shape[1]
                stats['B_equals_tN']+=same(b[::-1],c)
                stats['Q_equals_N']+=same(q,mul(c,I[a[0]]))
            # The S3 equation uses the common, raw scale and the native F.
            K,gaps=carrier(out)
            stats['S3_dual_degree_gap']+=j.pop(gaps)
            D=mul(out[:36],I[out[35]])
            eq(mod(j.prod(j.lift(out[1:36:2]),K),D),mod(j.prod(P2,out[36:]),D))
            if name!='directed':
                i=pos+(102400 if name=='historical' else 0)
                arch=native[i:i+len(k)].T.astype(np.int32)
                eq(mul(D,arch[35]),arch[:36])
                stats['raw_lead_differs_from_76']+=j.pop(arch[35]!=out[35])
                # Compare the native numerator directly on each batch prefix.
                sN=min(64,len(k))
                eq(mul(mod(j.prod(U,out[36:,:sN]),D[:,:sN]),
                      mul(arch[35,:sN],I[out[35,:sN]])),arch[36:,:sN])
                stats['native_N_direct_checks']+=sN
                upd(kn,mod(j.prod(U,K),D))
            for key,arr in zip(hashes,(s,norm[1:],norm[:1],norm,raw,out,K)):
                upd(hashes[key],arr)
        hashes={key:h.hexdigest() for key,h in hashes.items()}
        for key in ('input','final_DQ_sha','retained_scale','gauge_normal'):
            assert hashes[key]==v5[name][key],(name,key,hashes[key],v5[name][key])
        for key in ('rows','full','gap'):
            assert stats[key]==phys['cohorts'][name][key]
        results[name]=dict(**stats,degree_hist=hist.tolist(),sha256=hashes)
        print('VERIFIED word interface',name,dict(stats),flush=True)
    assert ph.hexdigest()==phys['segments']['33']['y_sha']
    print('VERIFIED candidate digests',ph.hexdigest(),dg.hexdigest(),kn.hexdigest(),flush=True)
    assert dg.hexdigest()==phys['degree_sha']
    assert kn.hexdigest()==expected_K
    return dict(cohorts=results,physical_35_sha=ph.hexdigest(),degree_sha=dg.hexdigest(),
        native_K76_sha=kn.hexdigest(),total=103078,native_K76_rows=102414,
        normalization_errors=0,exit_or_inverse_errors=0,moment_errors=0,
        physical_no_gap_or_occupied_bypass_errors=0,S3_congruence_errors=0)

def main():
    proof=bound()
    p=budget(proof)
    point=collision()
    witness=fixed_case()
    t=2*witness['exact_same_output_scale_min_each_if_37_free']
    base=p['base_excluding_exit_T']
    p['fixed_example_bound']=dict(exit_both_T=t,front_T=base+t,
        conditional_B=j.score6(base+t))
    p['keep_normalization_plus_separate_any_scale_floor_B']=j.score6(
        base+p['old_normalization_T']+proof['any_output_scale']['min_both'])
    p['exclusions']=['A fused update that never exposes both boundaries',
        'A different S3 or nonlinear scan','A decoder allowed to fail on part of the promised domain']
    print('VERIFIED bound',proof['any_output_scale']['min_both'],point,flush=True)
    checked=validate()
    v=dict(scope='Word-level RS exit and restricted rank bounds. No new gate test.',
           **checked,collision=point,fixed_full_degree=witness,counts=proof,
           complete_Q=None,complete_T=None,HMR=None)
    h=dict(track='astra_exit',scope='Scaled endpoint, normalization, squarefree S3 input and carrier',
        verified=dict(word_rows=checked['total'],native_K76_sha=checked['native_K76_sha'],
        physical_35_sha=checked['physical_35_sha'],word_errors=0,
        unscaled_gcd_is_one=True,full_rank_same_lead=witness['rank_B_and_scaled_N'],
        separate_exact_exit_min_both_T=proof['any_output_scale']['min_both']),
        projected=dict(base_excluding_exit_T=base,
            exclusive_room_290_T=p['room_exclusive_T']['290']['replacement_exit'],
            conditional_separate_floor_B=p['separate_any_scale_bound']['conditional_B'],
            prior_295_is_incomplete=True,build=False,net_saving=None),
        missing=['Coherent stopping, parity, padding and gap routing',
            'Low-cost joint exit or changed S3 and masks','Remaining joins, global Q, gates, HMR and phase'],
        build=False,net_saving=None)
    for name,obj in [('receipt.json',dict(VERIFIED=v,PROJECTED=p)),('handoff.json',h)]:
        path=HERE/name
        text=json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+'\n'
        if '--replay' in sys.argv:
            assert j.read(path)==obj
        else:
            path.write_text(text,encoding='utf-8')
    print('VERIFIED',checked['native_K76_sha'],flush=True)
    print('PROJECTED',p['separate_any_scale_bound'],p['fixed_example_bound'],flush=True)

if __name__=='__main__':
    main()
