# SPDX-License-Identifier: Apache-2.0
r"""Small, deterministic word-level synthesis checks. No executable from other members.
Run only from synthesis with the mandatory PowerShell prefix and python -I -B ..\guard.py check.py.
"""
from pathlib import Path
import hashlib,json,time,sys,psutil
from collections import Counter
import numpy as np
from graded import send6,send9
from transfer import (
    BASIS,COORD,ELEM,ONE,ZERO,alpha,beta,gamma,field,steps,mul,plain,power,inv,
    coef,trim,prod,plus,scale,exact,translate,hasse,project,to6,to9,encode,decode,
    reverse6,reverse9,root_pair,dual_sum
)

HERE=Path(__file__).resolve().parent
BASE=HERE.parent
sys.path.insert(0,str(BASE.parent/'pair_council_03/chair'))
from dual import inputs
def sha(x):return hashlib.sha256(x).hexdigest()
def js(p):return json.loads((BASE/p).read_text(encoding="utf-8-sig"))
def read(s):return js('receipts/'+s+'.json')['VERIFIED']
def digest(row):return sha(np.array(row,dtype='<u2').tobytes())

def evidence():
    root=read('root_join')
    tower=read('tower')
    restore=read('restore')
    roll=read('roll')['rows'][1]
    end=read('end_tower')
    tail=end['ledger']
    sp=js('astra_split/receipt.json')['split']
    link=js('../pair_council_05/receipts/linked_H.json')['VERIFIED']
    assert root['sha_pairs']==tower['sha_root_inputs']==sp['pairs']
    assert root['sha_parent']==sp['parent']
    assert tower['root_cases']==restore['root_common']==sp['lanes']==102626
    assert restore['sha_h1']==root['sha_packet']==tower['sha_root_packets']
    assert restore['sha_h6']==tower['sha_h6']
    assert restore['sha_h9']==tower['sha_h9']==roll['sha_frontier']
    assert tuple(BASIS)==tuple(tower['basis'])
    assert restore['sha_common']==end['sha_common']==link['pair_sha256']==tower['sha_common']
    assert end['tower_basis'] and restore['phase_common']==102440
    assert not any([root['errors'],root['unpaid_HMR'],root['restoration_errors'],restore['word_errors'],
                    restore['payload_errors'],end['phase_errors'],end['restoration_errors'],end['unpaid_HMR']])
    for tag,direction in (('down','forward'),('up','inverse')):
        co=root[tag]
        assert co['polynomial_core']['T']==sp[direction]['T']-sp[direction]['breakdown']['route']['T']==2800173
        assert co['polynomial_core']['T']+co['routing_and_header']['T']==co['T_to_boundary']==2804710
        assert tail[tag+'_sha256']==roll[direction]['ledger_sha256']
        assert tail[tag+'_T']==roll[direction]['T']==22222
        assert tail['Q']==co['Q']==876
    assert tail['T']==roll['T_both']+tail['phase_T']+tail['packing_both']==65381
    late=read('deferred')
    assert late['forward']['T']+late['inverse']['T']==late['T_both']==176190
    assert late['errors']==late['unpaid_HMR']==0
    phase=js('gemini_phase/receipt.json')['VERIFIED']['depth11_fused_circuit']
    bill=phase['ledger']
    assert bill['T_bridge_forward']+bill['T_phase_core']+bill['T_bridge_inverse']==bill['T_total']==25131
    assert phase['phase_errors']==phase['restoration_errors']==phase['unpaid_HMR']==0
    gr=js('gemini_group/receipt.json')
    assert gr['VERIFIED']['suite_2_real_dqi']['h1_cyclic_dual_verified']==254
    assert gr['VERIFIED']['suite_4_bit_level_hmr']['controlled_const_mul_T']==12
    assert gr['PROJECTED']['dyadic_hybrid_arith_only_both_dirs_T']==326088
    assert gr['VERIFIED']['total_errors']==0
    return dict(scope='Imported receipt fields and links only, no duplicate execution of gate simulations',
        root_sha256=sp['parent'],packet_sha256=restore['sha_h1'],h6=tower['sha_h6'],h9=tower['sha_h9'],
        h9_down=tail['down_sha256'],h9_up=tail['up_sha256'],common=restore['sha_common'],
        root_cases=102626,restored_rows=tower['weighted']+tower['directed'],phase_common=102440,
        root_per_direction=2804710,tail9_both_with_phase=65381,defer_both=176190,
        gemini_phase_total=25131,gemini_group_dyadic_model=326088,basis=BASIS)

def basis_checks():
    for k in (64,8):
        g,delta=field(k)
        assert delta==power(g,k)^g
        width=k.bit_length()-1
        for a in range(k*k):
            x=ELEM[a]
            val=x
            for eta in steps(k):val=plain(val,val^eta)
            assert val==power(x,k)^x
            u,v=plain(val,inv(delta)),x^plain(g,plain(val,inv(delta)))
            assert COORD[u]==a>>width and COORD[v]==a%k
    assert all((COORD[x]>>11)==(x>>11) for x in range(4096))
    assert alpha==937 and beta==70
    return dict(delta64=field(64)[1],delta8=field(8)[1],projection_and_Lucas_basis_cases=4096+64,
                equal_MSB_labels=4096,fold_steps_64=steps(64),fold_steps_8=steps(8))

def ref(points):
    """Independent shift/reduce arithmetic, multiplying by one dual linear factor at a time."""
    d=[1];n=[0]
    for x,g in points:
        y=[0]+d
        z=[0]+n
        for i,v in enumerate(d):
            y[i]^=plain(x,v)
            z[i]^=plain(x,n[i])^plain(g,v)
        d,n=y,z
    return tuple(d),trim(n)
def local_ref(points,h):
    mask=(1<<(12-h))-1
    groups={}
    for x,g in points:
        y=COORD[x];p=y&~mask
        groups.setdefault(p,[]).append((ELEM[y&mask],g))
    return [(p,*ref(groups[p])) for p in sorted(groups)]

def packet(two):
    """Byte convention of R5 h=1, header big endian in time, coefficient bits little endian."""
    (l,u),(r,v)=two
    m,n=len(l)-1,len(r)-1
    assert m+n==35
    code=1 if not m else 0 if not n else m+3
    stream=[(code>>j)&1 for j in reversed(range(12+int(bool(m and n))))]
    for b,(d,a) in enumerate(two):
        k=len(d)-1
        for i in range(k):stream.extend((coef(a,i)>>j)&1 for j in range(12))
        for i,t in enumerate(d[:-1]):
            if i==k-1:assert t>>11==b*(k&1)
            stream.extend((t>>j)&1 for j in range(12-int(i==k-1)))
    assert len(stream)==851
    return np.packbits(stream,bitorder='little').tobytes()
def unpack_packet(w):
    s=np.unpackbits(np.frombuffer(w,np.uint8),bitorder='little').tolist()
    assert len(s)==856 and not any(s[851:])
    code=sum(v<<(11-i) for i,v in enumerate(s[:12]))
    m=35 if code==0 else 0 if code==1 else 2*code+s[12]-3
    p=12+int(0<m<35)
    def take(k):
        nonlocal p
        r=sum(v<<i for i,v in enumerate(s[p:p+k]));p+=k
        return r
    out=[]
    for b,k in enumerate([m,35-m]):
        n=trim([take(12) for _ in range(k)])
        d=tuple(take(12-int(i==k-1))^((b*(k&1)<<11) if i==k-1 else 0) for i in range(k))+(1,)
        out.append((d,n))
    assert p==851
    return tuple(out)

def phase_window(row,points):
    """Direct local specialization of the window polynomial to Y^8+Y."""
    refmap={COORD[x]:g for x,g in points if x!=0}
    visits=0
    for p,d,n in decode(row,9):
        quotient=exact(plus((0,)+n,(0,)*8+n) if n else ZERO,d)
        assert len(quotient)<=8
        for low,t in enumerate(ELEM[:8]):
            assert hasse(quotient,t,0)==refmap.get(p+low,0)
            visits+=1
    return visits

def consistency(points,stats,logs,refs=None,serial=None,compact_hash=None):
    assert len(points)==35 and all(bool(x)==bool(v) for x,v in points)
    d,n=ref(points)
    g,raw=send6(d,n,logs)
    if compact_hash is not None:compact_hash.update(raw)
    assert g==local_ref(points,6)
    row6=encode(g,6)
    assert reverse6(row6)==(d,n)
    groups=send9(decode(row6,6),logs)
    assert groups==local_ref(points,9)
    row9=encode(groups,9)
    assert reverse9(row9)==g and reverse6(encode(reverse9(row9),6))==(d,n)
    if refs is not None:
        assert row6==tuple(refs[0]) and row9==tuple(refs[1])
        stats['row_pairs_matching_external_cache']+=1
    stats['phase_window_values']+=phase_window(row9,points)
    children=root_pair(reverse9(row9))
    assert children==tuple(ref([(x,v) for x,v in points if x>>11==j]) for j in (0,1))
    w=packet(children)
    restored=unpack_packet(w)
    assert children==restored
    if serial is not None:serial.update(w)
    fr=[]
    for l,a in restored:
        fr.extend(to6(l,a,logs))
    assert encode(fr,6)==row6
    assert encode(to9(fr,logs),9)==row9
    stats["complete_cases"]+=1
    stats["h6_groups"]+=len(g);stats["h9_groups"]+=len(groups)
    stats["empty_left"]+=int(len(children[0][0])==1)
    stats["empty_right"]+=int(len(children[1][0])==1)
    stats["padding"]+=int(any(x==0 for x,v in points))
    stats["K"+str(len(children[1][0])-1)]+=1
    return digest(row6),digest(row9)

def weighted_cohort():
    data=inputs()
    assert data.shape==(102554,70) and sha(data[:102440].tobytes())==read('tower')['sha_common']
    # As in the chair's root and tower fixtures.
    more=[]
    for n in range(36):
        m=35-n
        for v in (list(range(1,m+1))+list(range(2048,2048+n)),[0]*m+list(range(4096-n,4096))):
            more.append(v+[int(x!=0) for x in v])
    a=np.vstack((data,np.asarray(more,dtype=np.uint16)))
    assert sha(a.tobytes())==read('root_join')['sha_pairs']
    # Only a small deterministic selection is used for the transfer. No gate replay.
    ix=list(range(0,102400,1600))+list(range(102400,102626))
    return ix,a[ix].copy()

def cases():
    # Filled groups, degree ties, and high-coordinate repetitions of order >8.
    for n in (0,1,2,7,8,15,16,17,18,19,27,34,35):
        yield [(0,0)]*(35-n)+[(ELEM[(32<<6)+j],1+(397*j)%4095) for j in range(n)]
    for s in (1,8,17):
        yield [(ELEM[(1<<6)+j],23) for j in range(s)]+[(ELEM[(38<<6)+j],57) for j in range(35-s)]
    yield [(ELEM[(1<<6)+j],1) for j in range(17)]+[(ELEM[(2<<6)+j],1) for j in range(17)]+[(0,0)]

def witnesses():
    # Two distinct order-16 cosets have identical monic subspace polynomials apart from the constant.
    z=[(0,0)]
    a=z*19+[(gamma^ELEM[i],1) for i in range(16)]
    b=z*19+[(gamma^ELEM[i],1) for i in range(16,32)]
    d,n=ref(a);e,f=ref(b)
    assert d!=e and n==f
    aa,bb=project(d,n,64,16);cc,dd=project(e,f,64,16)
    assert aa[:16]==cc[:16] and bb==dd and aa[16]!=cc[16]
    assert to6(d,n,[])!=to6(e,f,[])
    first=dict(case='two affine 16-cosets over a common high coordinate, 19 padding slots',
               first_changed_denominator_column=16,unchanged_tangent_through=15,
               difference=plus(aa[16],cc[16]),source_D_sha=[digest(d),digest(e)])
    # Keep D fixed. Lagrange weights force the first 16 changed moments to vanish.
    xs=[gamma^ELEM[i] for i in range(17)]
    delta=[]
    for v in xs:
        k=1
        for w in xs:
            if v!=w:k=plain(k,v^w)
        delta.append(inv(k))
    g=[1 if v!=1 else 2 for v in delta]
    ha=z*18+list(zip(xs,g))
    hb=z*18+list(zip(xs,[v^w for v,w in zip(delta,g)]))
    assert all(v for _,v in hb[18:])
    d,n=ref(ha);e,f=ref(hb)
    assert d==e and plus(n,f)==(0,)*18+(1,)
    aa,bb=project(d,n,64,17);cc,dd=project(e,f,64,17)
    assert aa==cc and bb[:16]==dd[:16] and plus(bb[16],dd[16])==(0,)*18+(1,)
    assert to6(d,n,[])!=to6(e,f,[])
    second=dict(case='same D, 18 padding slots, 17 Lagrange perturbations',
                first_changed_tangent_column=16,delta_g=delta,difference=plus(bb[16],dd[16]),
                source_N_sha=[digest(n),digest(f)])
    return first,second

def second_distribution(a):
    # Metadata from the existing h6 cache only. No polynomial replay here.
    hist=np.zeros(36,np.int64)
    for begin in range(0,102400,1600):
        v=a[begin:begin+1600,:35]>>6
        counts=np.bincount((v+64*np.arange(len(v))[:,None]).ravel(),minlength=64*len(v))
        largest_two=np.partition(counts.reshape(-1,64),-2,axis=1)[:,-2:]
        second=largest_two.min(axis=1)
        hist+=np.bincount(second,minlength=36)
    assert hist.sum()==102400 and not hist[18:].any()
    return hist[:18].tolist()
def source_hashes():
    name=['synthesis/check.py','synthesis/transfer.py','synthesis/graded.py','BRIEF.md','guard.py','limit.py',
        'astra_split/split.py','astra_split/receipt.json','astra_route/route.py',
        'astra_route/native.py','gemini_trace/check.py','gemini_trace/REPORT.md',
        'gemini_group/receipt.json','gemini_group/REPORT.md','gemini_phase/receipt.json',
        'gemini_phase/REPORT.md','../pair_council_03/chair/dual.py',
        '../pair_council_05/receipts/linked_H.json']
    name+=['chair/'+s for s in ('root_join.py','network.py','tower.py','tower.cpp',
        'roll.py','tail8.py','labels8.py','restore.py','end_to_end.py','defer.py')]
    name+=['receipts/'+s+'.json' for s in ('root_join','tower','restore','roll','end_tower','deferred')]
    return {f:sha((BASE/f).read_bytes()) for f in name}

def main():
    start=time.monotonic()
    evidence_join=evidence()
    bases=basis_checks()
    witness=witnesses()
    print('Basis, imported chains and witness pairs checked',flush=True)
    stats=Counter();logs=[];packs=hashlib.sha256();compact_hash=hashlib.sha256();outputs=[]
    ix,q=weighted_cohort()
    arrays=[]
    for h in (6,9):
        name=BASE/'tmp'/f'tower{h}.npy'
        if name.exists():
            a=np.load(name,allow_pickle=False,mmap_mode='r')
            assert sha(memoryview(a))==evidence_join['h'+str(h)]
            assert a.shape==(evidence_join["restored_rows"],70)
            arrays.append(a)
    for i,rec in zip(ix,q,strict=True):
        points=list(zip(map(int,rec[:35]),map(int,rec[35:]),strict=True))
        refs=(arrays[0][i],arrays[1][i]) if len(arrays)==2 else None
        outputs.append(consistency(points,stats,logs,refs,packs,compact_hash))
    print('Common and chair edges',len(q),round(time.monotonic()-start,3),flush=True)
    extra=list(cases())
    for pts in extra:outputs.append(consistency(pts,stats,logs))
    K=[stats.pop('K'+str(j),0) for j in range(36)]
    assert min(K)>=2 and sum(K)==stats['complete_cases']
    if len(arrays)==2:assert stats['row_pairs_matching_external_cache']==len(ix)
    hist=second_distribution(arrays[0]) if len(arrays)==2 else None
    hdist={}
    for q0,tan in ((64,True),(8,False),(8,True)):
        hs=[h for q1,r,h,b,t in logs if q0==q1 and tan==t]
        hdist[f'q{q0}_tangent_{tan}']=dict(steps=len(hs),maximum_order=max(hs),
                                                histogram=np.bincount(hs).tolist())
    # One explicit interpolation model for the first 6-fold block, no price for a full circuit.
    model={str(h):dict(field_products=6*35*(6*h+1),T_for_isolated_products=42*6*35*(6*h+1))
           for h in (0,1,2,3,17)}
    result=dict(SPDX_License_Identifier='Apache-2.0',
        VERIFIED=dict(scope='Small independent algebraic replay. Direct path uses compact columns. Via R5 uses direct Hasse diagonals. No reversible synthesis for the transfer.',
            external=evidence_join,basis=bases,tests=stats,root_right_degrees=K,
            weight_selection='indices 0,1600,...,100800',weighted=64,common_directed=40,extra_directed=114,
            root_edges=72,custom_edges=len(extra),cases_sha256=sha(q.tobytes()),h1_subset_sha256=packs.hexdigest(),compact_subset_sha256=compact_hash.hexdigest(),
            output_hashes_sha256=sha(repr(outputs).encode('ascii')),witnesses=witness,
            calls_including_R5_replay=hdist,second_largest_h6_102400_cache_only=hist,errors=0,
            source_hashes=source_hashes(),peak_RSS_before_write=psutil.Process().memory_info().peak_wset,
            seconds_before_write=round(time.monotonic()-start,3)),
        PROJECTED=dict(first_six_folds_only_if_public_h=model,all_T_forward=None,all_T_inverse=None,peak_Q=None))
    (HERE/'receipt.json').write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print("VERIFIED",stats,hdist,hist,round(time.monotonic()-start,3),flush=True)
if __name__=='__main__':main()

