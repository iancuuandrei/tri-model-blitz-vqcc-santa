# SPDX-License-Identifier: Apache-2.0
"""Independent RS accounting and clean-interface witnesses, not a gate implementation."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import eight as j
import csv, hashlib, io, json, math, zipfile
from collections import Counter
from fractions import Fraction
from rows35 import wire_layout
from involution import emit, recover, end

np, mul, I = j.np, j.mul, j.I
HERE = Path(__file__).resolve().parent
LAB = HERE.parents[1]
ARCH = LAB.parent/'dqi_astra76_grandfusion_q889'
SIX, SEVEN = LAB/'free_width_arch_06', LAB/'free_width_arch_07'
CUTS = tuple(range(9,35,2))
N = 103078
CO = {k:v for k,v in j.COHORTS.items() if k != 'all'}
read = j.read
sha = hashlib.sha256
def stamp(x):
    return sha(j.canonical_bytes(x)).hexdigest()
def bitcount(x):
    return int(np.count_nonzero(x))
def counts(x):
    return {k:bitcount(x[s]) for k,s in CO.items()}
def near(x,y):
    assert abs(x-y)<1.e-7,(x,y)
def rnd(x):
    return round(float(x),9)
def out(name,obj):
    (HERE/name).write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
def inputs():
    j.check7()
    docs = [ARCH/'RESULTS.json',ARCH/'evidence.zip',LAB/'s3_chien_s2_council_01'/'RESULTS.json',
            SIX/'tmp'/'tape.npy', SIX/'receipts'/'recent.json', SIX/'receipts'/'exchange.json',
            SIX/'receipts'/'involution.json', SIX/'astra_exit'/'receipt.json',
            SEVEN/'receipts'/'combined.json', SEVEN/'receipts'/'chain.json',SEVEN/'receipts'/'budget.json',
            LAB/'free_width_arch_04'/'receipts'/'mask3.json',
            LAB/'free_width_arch_03'/'astra_gauge'/'receipt.json',LAB/'architecture_review_07'/'evidence.json']
    return {x.relative_to(LAB.parent).as_posix():j.digest(x) for x in docs}

def audit76():
    a=read(ARCH/'RESULTS.json')
    assert j.digest(ARCH/'RESULTS.json')=='8923b75de704fbad77eb93d093a687442bdc1288bd493f06de1922a135ea1e87'
    assert j.digest(ARCH/'evidence.zip')==a['evidence_sha256']
    assert a['Q']==889 and a['build']==76 and a['status']=='PASS'
    assert a['static_T']==sum(a['static_classes'].values())==a['raw_T']-a['postpass_saving']==325796
    off=a['official']
    for k,n in [('official',307200),('native',512000),('historical',4352)]:
        assert a[k]['verified_shots']==n and a[k]['value_errors']==a[k]['phase_errors']==0
    assert [r['charged_total'] for r in off['draws']]==[r['charged_total'] for r in a['native']['draws'][:3]]
    totals=[]; static=Counter(); charges=Counter()
    root='receipts/'+a['sha256'][:16]+'/'
    with zipfile.ZipFile(ARCH/'evidence.zip') as archive:
        def rows(path):
            return csv.DictReader(io.StringIO(archive.read(path).decode('utf-8-sig')))
        for row in rows('isolated/receipts/accounting/charge_paths.csv'):
            static[row['stage']]+=int(row['charged_static'])
        for i,d in enumerate(off['draws']):
            z=json.loads(archive.read(root+f'official-{i}.json'))
            assert z['verified_shots']==102400 and z['circuit_sha256']==a['sha256']
            assert z['status']=='PASS' and z['value_errors']==z['phase_errors']==0
            assert z['num_qubits']==889 and z['max_toffoli_count']==a['static_T']
            total=sum(z['shot_operation_counts'][k] for k in ('CCX','CCZ','CSWAP'))
            assert total==d['charged_total'] and z['toffoli_count']==total/102400
            eps=-math.expm1(-128*math.log(2)/102400)
            r=math.log(2)/-math.log(.5+2*math.sqrt(eps))
            assert abs(z['repetition_factor']-r)<1.e-13
            assert abs(r*889**2*(total/102400)-d['score'])<.001
            totals.append(total)
        stages=list(rows(root+'official_stages.csv'))
        for i,total in enumerate(totals):
            t={row['stage']:float(row[f'official-{i}'])*102400 for row in stages if row['stage']!='total'}
            assert sum(round(x) for x in t.values())==total and all(abs(x-round(x))<1e-4 for x in t.values())
            charges.update({k:round(x) for k,x in t.items() if x})
    assert sum(totals)==sum(charges.values())==off['charged_total']==99921998959
    assert len(totals)==3 and off['mean_T']==sum(totals)/307200
    assert abs(r*889**2*off['mean_T']-off['mean_score'])<.001
    assert sum(static.values())==a['static_T']
    prior=read(LAB/'s3_chien_s2_council_01'/'RESULTS.json')['VERIFIED']
    assert dict(+static)==prior['stages_static']
    for k in charges:
        near(charges[k]/307200,off['stage_means'][k])
        near(charges[k]/307200,prior['reconstructed_means'][k])
    groups={'front':('extract','terminal','synthesis','synthesis_return','terminal_return','extract_return'),
            'S3':('converter','converter_return'),'Chien':('chien',)}
    summary={}
    for k,keys in groups.items():
        raw=sum(static[h] for h in keys); charged=sum(charges[h] for h in keys)/307200
        summary[k]=dict(static=raw,mean_charged=charged,static_minus_mean=rnd(raw-charged))
    near(sum(x['mean_charged'] for x in summary.values()),off['mean_T'])
    assert sum(x['static'] for x in summary.values())==325796
    return dict(archive=76,Q=889,official_mean_B=off['mean_score']/1e9,official_shots=307200,
        native_shots_including_official_streams=512000,history_shots=4352,value_errors=0,phase_errors=0,
        raw=a['raw_T'],static=a['static_T'],charged_draw_totals=totals,charged_total=sum(totals),
        mean_T=off['mean_T'],charged_below_static=rnd(a['static_T']-off['mean_T']),
        R0=z['repetition_factor'],stages=summary,replayed_stage_charged_totals=dict(charges),
        provenance='Archive only. Draw totals from the three shot operation ledgers. Stage split from replay, Chien residual.')

def gate_ledger(z,n=N):
    assert z['rows']==n and z['peak_Q']<=889
    assert z['failed_values']==z['failed_phases']==z['unclean_scratch']==0
    assert z['sign_lane_pairs']==n*(z['HMR_forward']+z['HMR_return'])
    for k in ('forward','return'):
        assert z[k+'_T']==sum(z[k+'_ops'].get(g,0) for g in ('CCX','CCZ','CSWAP'))
    return z['forward_T']+z['return_T']

# Physical word indices. The steps are also rebuilt without the imported layout.
layout={}
a,b=[0],[]
for m in range(36):
    layout[m]=(a,b,list(range(2*m+1,71)))
    assert tuple([x[0]//12 for x in vs] for vs in wire_layout()[1][m])==layout[m]
    a,b=[2*m+1,2*m+2]+b,a
def residue(a,s,n):
    m=len(a)-1
    return np.stack([np.bitwise_xor.reduce(mul(a,s[m+i:2*m+i+1][::-1]),axis=0) for i in range(n)])
def chart(a,s):
    m=len(a)-1
    defect=np.argmax(a[::-1]!=0,axis=0)
    return np.where(np.arange(m)[:,None]<defect,s[:m],s[m:2*m])
def frame(raw,idx,m,a,b):
    v=raw.copy()
    d,q,_=layout[m]
    v[np.ix_(d+q,idx)]=np.vstack((a,b))
    return v
def put(h,x):
    h.update(j.canonical_bytes(x))
def state_hashes():
    return {m:{name:sha() for name in ('in_B','in_R','out_R','in_E','out_DQ')} for m in CUTS}

def observe_site(m,ids,a,b,e,s,level,raw,hs):
    # This is a comparator of archived fixtures, never a candidate processor.
    ok=level[ids]>=m+2
    ix=ids[ok]
    x,y=a[:,ok],b[:,ok]
    R=chart(x,s[:,ix])
    ht=hs[m]
    full=frame(raw,ix,m,x,y)
    put(ht['in_B'],full)
    rr=frame(raw,ix,m,x,R)
    put(ht['in_R'],rr)
    rr[2*m+1:2*m+5,ix]=e[:,ok]
    put(ht['out_R'],rr)
    full[2*m+1:2*m+5,ix]=e[:,ok]
    put(ht['in_E'],full)

def finish_gaps(z,at,visit,jumps):
    # Only non-unit continuations after the observed first gap, reference side.
    for k in range(35):
        ids=np.flatnonzero(at==k)
        if not len(ids):continue
        d,q,e=j.ag.decode(z[:,ids],k)
        for t,sel in j.groups(j.first(e)):
            if t==len(e):continue
            h=t+1; assert k+h<=35
            w=ids[sel]
            z[:,w]=j.ag.encode(*j.ag.forward(d[:,sel],q[:,sel],e[:,sel],h))
            at[w]+=h;visit[k+h,w]=True;jumps[h]+=len(w)
    j.eq(j.degree_code(z[1:]),at)

def observe():
    tape=j.data6()
    assert j.sha(tape)==j.rec6('tape')['VERIFIED']['hash']
    hs=state_hashes()
    prefix_in,prefix_out=sha(),sha()
    active=tape[:,70].astype(np.int32)
    assert active.max()==35
    reached=np.zeros((36,N),bool)
    degrees=np.zeros(N,np.int32)
    stats={}
    c7=j.rec7('chain')['VERIFIED']['cohorts']
    inv=j.rec6('involution')['VERIFIED']['cohorts']
    legacy=read(SIX/'astra_exit'/'receipt.json')['VERIFIED']['cohorts']
    for k,sl in CO.items():
        jumps=Counter();raw_digest=sha();dk_digest=sha();norm_digest=sha()
        for pos,v in j.batches6(k,4096):
            s,l=v['S'],v['level']
            n=len(l);sub=slice(sl.start+pos,sl.start+pos+n)
            raw=np.vstack((j.homogeneous(n),s));put(prefix_in,raw)
            z=j.blank(71,n);at=np.zeros(n,np.int32);visit=reached[:,sub]
            ids=np.arange(n);a=raw[:1];b=a[:0]
            for m in range(36):
                j.eq(ids,np.flatnonzero(l>=m))
                visit[m,ids]=True
                if m>=9 and m%2:
                    old=frame(raw,ids,m,a,b)
                    put(prefix_out if m==9 else hs[m-2]['out_DQ'],old)
                if m==35:
                    z[:,ids]=j.ag.encode(a,b,b[:0])
                    at[ids]=m
                    break
                e=residue(a,s[:,ids],4 if m in CUTS else 2)
                if m in CUTS:observe_site(m,ids,a,b,e,s,l,raw,hs)
                ok=e[0]!=0
                ix=ids[~ok]
                if len(ix):
                    d=a[:,~ok]
                    tail=residue(d,s[:,ix],70-2*m)
                    assert not tail[0].any()
                    z[:,ix]=j.ag.encode(d,b[:,~ok],tail)
                    at[ix]=m
                ids=ids[ok];j.eq(ids,np.flatnonzero(l>m))
                d,q=a[:,ok],b[:,ok]
                t=I[e[0,ok]];u=I[d[0]]
                L=mul(u,t)
                M=mul(u,mul(e[1,ok],j.sq(t))^(mul(L,d[1]) if m else 0))
                j.eq(np.stack((L,M)),v['f'][m][:,ids])
                assert not v['f'][m][:,l<=m].any()
                a=j.blank(m+2,len(ids))
                a[:-1]=mul(d,L);a[1:]^=mul(d,M)
                if m:a[2:]^=q
                b=d;jumps[1]+=len(ids)
            j.eq(l,at)
            finish_gaps(z,at,visit,jumps)
            degrees[sub]=at
            put(raw_digest,z);put(norm_digest,j.ag.unscale(z))
            dk=emit(z)
            j.eq(recover(dk),z)
            put(dk_digest,dk)
        data=c7[k]; ref=inv[k]; cut=active[sl];final=degrees[sl]
        assert raw_digest.hexdigest()==ref['hashes']['raw']
        assert norm_digest.hexdigest()==ref['hashes']['gauge_normal']
        assert dk_digest.hexdigest()==ref['hashes']['D_K']==data['hashes']['D_K']
        assert np.bincount(final,minlength=36).tolist()==legacy[k]['degree_hist']
        assert bitcount(final>cut)==legacy[k]['gap']
        assert {f'jump_{h}':v for h,v in jumps.items() if v}=={h:v for h,v in data['statistics'].items() if h.startswith('jump_')}
        assert bitcount((cut<9)&reached[9,sl])==data['statistics']['off_reaches_9']
        assert sum(bitcount(~reached[m,sl]) for m in CUTS)==data['statistics']['partial']
        stats[k]=dict(n=len(cut),degree_35=bitcount(final==35),unit_35=bitcount(cut==35),
            gaps=bitcount(final>cut),padded=bitcount(final<35),jumps_by_size=dict(sorted(jumps.items())),
            degree_9_via_gap=bitcount((cut<9)&reached[9,sl]),
            raw_sha=raw_digest.hexdigest(),DK_sha=dk_digest.hexdigest(),terminal_inverse_mismatch=0)
    assert sum(sum(v for h,v in r['jumps_by_size'].items() if h>1) for r in stats.values())==1721
    return active,degrees,reached,stats,{m:{k:h.hexdigest() for k,h in d.items()} for m,d in hs.items()},(prefix_in.hexdigest(),prefix_out.hexdigest())

def extend(base,*blocks):
    # Rank of independent bit functions on the sample columns.
    p=base.copy()
    for x in blocks:
        bits=np.packbits(((x[:,None,:]>>np.arange(12,dtype=np.int32)[None,:,None])&1).astype('u1'),
                         axis=2,bitorder='little')
        for row in bits.reshape(-1,bits.shape[-1]):
            u=int.from_bytes(row,'little')
            while u:
                h=u.bit_length()
                if h not in p:
                    p[h]=u
                    break
                u^=p[h]
    return p
def affine(*blocks):
    n=blocks[0].shape[1]
    return extend({n:(1<<n)-1},*blocks)
def witness(m,a,b,s,levels):
    R=chart(a,s);e=residue(a,s,4)
    bp=I[a[:1]]
    rank={}
    base=affine(a,bp,s[2*m+4:])
    for name,t in [('raw',s[2*m:2*m+4]),('projected',e)]:
        common=extend(base,t)
        # 864 + 12m independent columns in the joint set also certifies both 864-column subsets.
        w=len(extend(common,b,R))-1
        assert w==864+12*m
        rank[name]=w
    # Active common frames span every nonconstant coordinate. On the dropped
    # paths just the defect of their equalities is needed, including the flag.
    ids=np.flatnonzero((levels[:102400]>=m)&(levels[:102400]<m+2))[:1024]
    src=j.data6()[ids].T.astype(np.int32)
    d,q=j.rows6(dict(level=src[70],f=src[71:].reshape(35,2,-1)),m)
    u=np.vstack((j.homogeneous(len(ids)),src[:70]))
    D,Q,_=layout[m]
    diffA=d^u[D];diffB=q^u[Q]
    p=affine(I[d[:1]])   # the all-ones vector on drops is the control change
    x=extend(p,diffA); y=extend(x,diffB)
    assert len(p)==13 and len(y)<=24*m+25
    return dict(joint=rank,drop_witness_count=len(ids),drop_sha=j.sha(ids.astype('<u4')),
                rank_packet_and_bit=len(p),rank_plus_A=len(x),rank_plus_AB=len(y),
                controller_frozen_both=2*len(p)-1,
                controller_extra_raw_joined_to_entry_chart_both=2*len(x)-1,
                controller_raw_separate_both=2*len(y)-1)

def sites(level,deg,reach,hashes,prefix):
    h=j.rec7('combined')['VERIFIED']
    lead=h['prefix']
    assert (lead['input_sha'],lead['output_sha'])==prefix
    assert lead['control_sha']==j.sha((level>=9).astype('<u2'))
    assert gate_ledger(lead)==23434 and lead['peak_Q']==889
    assert sum(lead['rows_fwd'].values())+39==lead['forward_T']==11759
    assert sum(lead['rows_rev'].values())+69==lead['return_T']==11675
    assert gate_ledger(h['fixed'])-108==32036
    assert gate_ledger(j.rec7('short')['VERIFIED']['common'])==13886
    old=j.rec6('recent')['VERIFIED']['sites']
    oldex=j.rec6('exchange')['VERIFIED']['sites']
    wids=np.flatnonzero(level[:102400]==35)
    assert len(wids)==2794
    src=j.data6()[wids].T.astype(np.int32)
    ref=dict(level=src[70],f=src[71:].reshape(35,2,-1))
    by={}; prior=prefix[1];ranks={}
    for m in CUTS:
        z=old[str(m)];p,y=z['port'],z['rows_E']
        sig=hashes[m]
        assert [sig[k] for k in ('in_R','out_R','in_E','out_DQ')]==[p['input_hash'],p['output_hash'],y['input_hash'],y['output_hash']]
        assert prior!=sig['in_B'] and sig['out_R']!=sig['in_E']
        prior=sig['out_DQ']
        sel=level>=m+2; drop=(level>=m)&~sel
        assert bitcount(sel)==z['active'] and counts(sel)==z['active_cohorts']
        assert oldex[str(m)]['units']==bitcount(level>=m)
        assert j.sha(sel.astype('<u2'))==z['control_sha']
        gross=gate_ledger(p)+gate_ledger(y)
        for t in (p,y):
            assert t['peak_Q']==889 and t['inside_fwd']+69==t['forward_T'] and t['inside_back']+39==t['return_T']
        assert p['inside_fwd']==p['inside_back']==54*m+612
        assert (y['inside_fwd'],y['inside_back'])==(84*m+1302,84*m+1326)
        assert gross-216==276*m+3852
        a,b=j.rows6(ref,m)
        ranks[m]=witness(m,a,b,src[:70],level)
        by[m]=dict(entered=bitcount(level>=m),active=bitcount(sel),active_cohorts=counts(sel),
            lost_to_next_mask=bitcount(drop),lost_cohorts=counts(drop),lost_to_gap=bitcount(drop&(level<deg)),
            endpoint_via_gap=bitcount(reach[m+2]&~sel),false_if_terminal_degree=bitcount((deg>=m+2)&~sel),
            port_T=gate_ledger(p)-108,rows_T=gate_ledger(y)-108,closed_T=gross,local_T=gross-216,
            clean_chart_min_T=48*m,active_sha=z['control_sha'],frames=sig)
    assert sum(x['lost_to_next_mask'] for x in by.values())==lead['active']-2794==99415
    a,b=j.rows6(ref,35)
    # At full degree C = rev_34([AS]_{0:35}), and B*C == 1 mod A in X.
    A,B=a[::-1],b[::-1]
    C=j.prod(a,src[:35])[:35][::-1]
    mon=mul(A,I[A[-1]])
    unit=j.stress.divide(j.prod(B,C),mon)[1]
    assert (unit[0]==1).all() and not unit[1:].any()
    DK=emit(j.ag.encode(a,b,b[:0]))
    j.eq(DK[:36],A)
    j.eq(j.stress.divide(j.prod(j.lift(A[1::2]),DK[36:]),mon)[1],C)
    term={name:len(affine(A,B,o))-1 for name,o in [('A_B_C',C),('A_B_K',DK[36:])]}
    assert set(term.values())=={1272}
    origins=dict(rows=len(wids),weighted_unit35_sha=j.sha(wids.astype('<u4')),
        terminal_joint=term,terminal_same_scale_clean_min_both=840,
        prefix_closed_T=23434,prefix_live_T=23326,prefix_active=lead['active'],
        prefix_off=lead['off'],prefix_out_sha=prefix[1],
        gate_ledger_scope='Archived local gate receipts checked against physical word frames. No gate run here.')
    return by,ranks,origins

def windows(by,level):
    out={}
    for m in j.WINDOWS:
        hashes={k:sha() for k in ['in','live_mid','out','entry_packet','exit_packet']}
        n=changed=0
        for pos,v,sel,a,b,t,d,q in j.batches8(m):
            s,l=v['S'],v['level']
            idx=np.flatnonzero(sel);raw=np.vstack((j.homogeneous(len(l)),s))
            j.eq(l,level[pos:pos+len(l)])
            j.eq(t,s[2*m:2*m+8,idx])
            x=frame(raw,idx,m,a,b);y=frame(raw,idx,m+4,d,q)
            p0,p1=j.blank(1,len(l)),j.blank(1,len(l))
            if len(idx):
                p0[:,idx]=I[a[0]];p1[:,idx]=I[d[0]]
                assert p0[:,idx].all() and p1[:,idx].all()
            j.eq(x[:,~sel],raw[:,~sel]);j.eq(y[:,~sel],raw[:,~sel])
            j.eq(x[2*m+9:],y[2*m+9:])
            u,w=j.rows6(j.subset(v,sel),m+2)
            mid=frame(raw,idx,m+2,u,w)
            for k,buf in [('in',x),('live_mid',mid),('out',y),('entry_packet',p0),('exit_packet',p1)]:
                put(hashes[k],buf)
            n+=len(l);changed+=bitcount((l>=m+2)&~sel)
        sig={k:t.hexdigest() for k,t in hashes.items()}
        assert n==N and changed==by[m+2]['lost_to_next_mask']
        assert sig['out']==by[m+2]['frames']['out_DQ']
        assert sig['live_mid']==by[m+2]['frames']['in_B']!=by[m]['frames']['out_DQ']
        assert sig['in']!=by[m]['frames']['in_B']
        core=by[m]['local_T']+by[m+2]['local_T']
        add=48*(2*m+2); sel=level>=m+4
        out[m]=dict(total=n,active=bitcount(sel),off=bitcount(~sel),cohorts=counts(sel),raw_bypass_sha=sig,
            common_control_sha=j.sha(sel.astype('<u2')),changed_first_enable=changed,
            newly_disabled_cohorts=counts((level>=m+2)&~sel),
            baseline_closed_harness=core+432,local_T=core,clean_charts_min=add,strict_below=core+add,
            largest_integer_internal=core+add-1,largest_integer_including_108_test=core+add+107,
            scalar_M_only_max=(core+add-1)//42)
    assert [v['strict_below'] for v in out.values()]==[14184,19368,24552]
    return out

def terminal_screen():
    # Fixed 35 distinct positions. At fixed scales the two S3 frames contain
    # evaluations proportional to w and 1/w. Recompute the old affine-section
    # count, then bound a single pair using the exact additive sums in GF(4096).
    z=read(SIX/'astra_exit'/'receipt.json')['VERIFIED']['counts']
    m=4095
    x=np.arange(4096,dtype=np.int32)
    assert (mul(x[1:],I[x[1:]])==1).all()
    f=1-2*(I[x]&1);f[0]=0
    for i in range(12):
        h=1<<i
        r=f.reshape(-1,2*h)
        a,b=r[:,:h].copy(),r[:,h:].copy()
        r[:,:h],r[:,h:]=a+b,a-b
    assert int(f@f)==4096*4095
    exact=int(abs(f).max())
    def limit(beta):
        cap=[]
        for h in range(25):
            d=1<<h
            n=(m+(d-1)*beta)//d
            p=(1+math.isqrt(1+8*((1<<(24-h))-1)))//2
            cap.append(min(n,p,m))
        dp=[1]
        for _ in range(35):
            nxt=[0]*(len(dp)+24)
            for i,a in enumerate(dp):
                for h,b in enumerate(cap):
                    if a*b>nxt[i+h]:nxt[i+h]=a*b
            dp=nxt
        assert all(a>=b for a,b in zip(dp,dp[1:]))
        size=(m-sum(range(1,35)))*m**32
        r=max(i for i,v in enumerate(dp) if v>=size)
        assert dp[r+1]<size and str(size)==z['any_output_scale']['fixed_slice_min_cases']
        return dict(character_max=beta,pair_caps=cap,codimension_max=r,rank_min=840-r,
                    bound_both_Q889=2*(840-r-457),clean_both=2*(840-r-420),
                    slice_min=str(size),upper_at_next=str(dp[r+1]))
    old=limit(515);new=limit(exact)
    assert old['pair_caps']==z['single_pair_caps'] and old['upper_at_next']==z['any_output_scale']['upper_at_next']
    assert old['bound_both_Q889']==654 and new['bound_both_Q889']>=654
    return dict(inherited=old,refined=new,scope='Separate exact S3 conversion on all admissible full-degree unit paths, arbitrary output scale. No application to a fused scan.')

def budget(cert,by,ranks,win,term):
    core=sum(z['local_T'] for z in by.values())+23434
    rank=sum(z['clean_chart_min_T'] for z in by.values())
    gross=sum(z['closed_T'] for z in by.values())
    assert gross-26*108==125424 and (core,rank)==(148858,13104)
    assert core==145434-14226-5784+23434 and rank==13440-336
    prices={name:sum(v[name] for v in ranks.values()) for name in
            ('controller_frozen_both','controller_extra_raw_joined_to_entry_chart_both','controller_raw_separate_both')}
    fixed,joined,raw=prices.values()
    assert fixed==325 and fixed<=joined<=raw
    flip=read(LAB/'free_width_arch_04'/'receipts'/'mask3.json')['VERIFIED']['cases']['truth_table']
    remask=gate_ledger(flip['remask'],16384)
    assert remask==138 and gate_ledger(flip['make_clear'],16384)==108
    norm=gate_ledger(read(LAB/'free_width_arch_03'/'astra_gauge'/'receipt.json')['VERIFIED']['physical_unscale'])
    assert norm==6084
    s3=cert['stages']['S3']['mean_charged']; chien=cert['stages']['Chien']['mean_charged']
    R0=Fraction(str(cert['R0']))
    def cap(g,q):
        return Fraction(g*10**9,q*q)/R0
    def cost_B(t,q=889):return rnd(float(R0)*q*q*t/1e9)
    legacy=s3+norm+654
    newer=s3+norm+term['refined']['bound_both_Q889']
    ref=read(LAB/'architecture_review_07'/'evidence.json')['PROJECTED']
    near(ref['legacy_exit_comparator_T'],legacy)
    assert ref['regular_subtotal_T']==core
    seen={m+i for m in win for i in (0,2)}
    assert len(seen)==6
    loc=sum(by[i]['local_T'] for i in seen)
    price=sum(by[i]['clean_chart_min_T'] for i in seen)
    assert (loc,price)==(52920,5184)
    other=core-loc; rest_rank=rank-price
    scalar=4*42*sum(CUTS); strand=4*42*sum(m*(m-1)//2 for m in CUTS)
    scenarios={'no_controller_legacy654':0,'packet_only_tariff_13_pairs':13*remask,
               'standalone_frozen_controller_floor':fixed,'raw_reset_joined_to_entry_chart_floor':joined,
               'raw_reset_separate_floor':raw}
    minima={name:cost_B(core+rank+chien+legacy+add) for name,add in scenarios.items()}
    minima['raw_reset_joined_new_bound']=cost_B(core+rank+chien+newer+joined)
    minima['scalar_charts_with_S3_only']=cost_B(core+scalar+chien+s3)
    minima['raw_joined_S3_even_without_norm_or_conversion']=cost_B(core+rank+chien+s3+joined)
    limits={}; widths={}
    for g in (285,290,300):
        ceiling=float(cap(g,889)); spare=ceiling-core-chien;sep=spare-rank;prev=sep-legacy
        for key,x in [('left_for_extra_and_exit',spare),('left_for_exit_after_chart_min',sep),('left_over_legacy_scenario',prev)]:
            near(ref['budgets'][str(g)][key],x)
        limits[g]=dict(total_exclusive=rnd(ceiling),min_integer_cut_from_charged_mean=math.floor(cert['mean_T']-ceiling)+1,
            all_extras_and_exit=rnd(spare),after_chart_min=rnd(sep),after_charts_and_old_S3_only=rnd(sep-s3),
            old_S3_norm_654=rnd(prev),old_S3_norm_refined=rnd(sep-newer),
            after_13_remask_tariffs_legacy=rnd(prev-13*remask),
            after_chart_and_joined_reset_min_including_exit=rnd(sep-joined),
            after_joined_reset_legacy=rnd(prev-joined),after_joined_reset_refined=rnd(sep-joined-newer),
            after_separate_reset_legacy=rnd(prev-raw),after_scalar_chart_min_including_exit=rnd(spare-scalar),
            three_fusions_plus_all_unpriced_if_7_other_charts_separate=rnd(ceiling-chien-other-rest_rank),
            three_fusions_plus_unpriced_beyond_legacy_if_7_other_charts_separate=rnd(ceiling-chien-other-rest_rank-legacy))
    for q in (888,889,890,891,900,901,913,925,937):
        # A width increase can also weaken the 654 lower bound by 2 per added bit.
        exit_floor=max(0,2*(term['inherited']['rank_min']-(q-432)))
        d={}
        for g in limits:
            c=cap(g,q);s=float(c)-core-chien-rank
            d[g]=dict(total_exclusive=rnd(c),integer_max=math.ceil(c)-1,drop_vs_889=rnd(cap(g,889)-c),
                      room_after_charts_including_exit=rnd(s),legacy_Q_adjusted=rnd(s-s3-norm-exit_floor))
        widths[q]=dict(spare=q-865,whole_spare_words=(q-865)//12,
                      match_76_required_T_change=rnd(cert['mean_T']*(1-(889/q)**2)),
                      inherited_exit_floor_Q=exit_floor,targets=d)
    return dict(regular_core_T=core,closed_prefix_T=23434,one_global_packet_pair_in_prefix=108,
        later_26_closed_tests_T=gross,removed_harness_T=26*108,
        projection_T=sum(z['port_T'] for z in by.values()),pivots_T=sum(z['rows_T'] for z in by.values()),
        separate_52_min=rank,scalar_only_charts_min=scalar,one_literal_strand_tariff_T=strand,
        three_windows=dict(covered=sorted(seen),local=loc,chart_floor=price,comparison=price+loc,
            complement=sorted(set(CUTS)-seen),other_local_without_prefix=other-23434,other_chart_floor=rest_rank,
            fixed_part_including_prefix_and_other_chart_floor=other+rest_rank),
        control_models=prices,remask_price_if_both_flags_supplied=remask,
        separate_normalization=norm,legacy_comparator=rnd(legacy),limits_strict_T=limits,
        conditional_scenarios_B=minima,Q_sensitivity=widths,
        scope='Q=889 except sensitivity, same zero-error multiplier, old Chien replay. One T per static local T. Alternate scenarios, never additive. No cost for any unlisted task implied.',
        missing=['connected gates for 13 links','activation, stopping, jumps and inverse routing',
                 'terminal, padding, masks and Chien compatibility','global width, HMR, phase and charged trials'],
        gate_T=None,HMR=None,phase=None,complete_T=None,complete_Q=None,new_score=None,net_saving=None,build=False)

def main():
    digests=inputs()
    cert=audit76()
    term=terminal_screen()
    print('Archive',cert['mean_T'],'terminal floor',term['refined']['bound_both_Q889'],flush=True)
    level,deg,reach,stats,hs,pref=observe()
    print('Trajectories',[(k,v['unit_35'],v['gaps']) for k,v in stats.items()],flush=True)
    by,ranks,origins=sites(level,deg,reach,hs,pref)
    win=windows(by,level)
    p=budget(cert,by,ranks,win,term)
    v=dict(scope='Accounting and word references only. Archived gate measurements were read, no new gates.',
           archived_76=cert,cohorts=stats,sites=by,windows=win,ranks=ranks,witness=origins,terminal=term,
           sources=digests,gate_T=None,HMR=None,phase=None,global_Q=None)
    hand=dict(track='max_cost',scope='Audit Q889, 13 links and three 2+2 windows. Clean-interface rank witnesses.',
        verified=dict(samples=N,local_both=[x['local_T'] for x in win.values()],
            mask_changes=[x['changed_first_enable'] for x in win.values()],
            weighted_regular35=stats['weighted']['unit_35'],terminal_rank=origins['terminal_joint']),
        projected=dict(regular_T=p['regular_core_T'],rank_if_separate=p['separate_52_min'],
             control_models=p['control_models'],S3_any_scale_min=term['refined']['bound_both_Q889'],
             target285=p['limits_strict_T'][285],gate_T=None,HMR=None,phase=None,complete_Q=None,new_score=None,
             build=False,net_saving=None),missing=p['missing'],build=False,net_saving=None)
    out('receipt.json',dict(VERIFIED=v,PROJECTED=p))
    out('handoff.json',hand)
    print('VERIFIED',hand['verified'],'PROJECTED',hand['projected'],flush=True)
if __name__=='__main__':
    main()
