# SPDX-License-Identifier: Apache-2.0
"""Isolated falsifier for S2's HMR quarter payment in #76. No circuit generation.

Uses the Apache-2.0 archive's text metadata only, and the isolated algebra
of council/chair and source76. Upstream builder Syed Asad Ali, copyright
2026 Syed Asad Ali. See ../../source76/NOTICE and stack/code/npclose.py
for all prior credits. No upstream files are modified or extracted.
"""
from pathlib import Path
import collections, csv, hashlib, io, itertools, json, os, re, sys, zipfile

HERE = Path(__file__).resolve().parent
R = HERE.parents[1]
SRC = R/'source76'
AR = R.parent/'dqi_astra76_grandfusion_q889'
assert Path.cwd() == HERE and sys.flags.isolated and sys.dont_write_bytecode
assert os.environ['CUDA_VISIBLE_DEVICES'] == '' and os.environ['OMP_NUM_THREADS'] == '1'

def sha(b):
    return hashlib.sha256(b).hexdigest()

def archived():
    """Cross-check pre-lowering calls with the isolated accounting and live range."""
    with zipfile.ZipFile(SRC/'vendor/dqi_source.zip') as z:
        def body(end):
            name, = [s for s in z.namelist() if s.endswith('/'+end)]
            assert z.getinfo(name).file_size < 30000 and end.endswith('.py')
            return z.read(name)
        crt = body('fused_crt_synthesis.py')
        assert b'Arithmetic.emit_closing(builder, flat(D[:2]), flat(P)' in crt
        assert b'builder.hmr(temporary, old_P)' in crt
        assert b'for beta, target in enumerate(N)' in crt
        phase = body('scalar_inverse_phase.py')
        assert b'count=4 if root is True else 6' in phase
    npcl = (SRC/'stack/code/npclose.py').read_bytes()
    assert b'c = init_norm(builder, norm[:6], norm[6:]' in npcl
    ce = (SRC/'stack/code/confluent_ext.py').read_bytes()
    assert b'RIPPLE_SLOTS = tuple(range(31, 14, -2))' in ce
    assert b'for i in range(32, -1, -1)' in ce and b'Pw, i, guarded=False' in ce
    with zipfile.ZipFile(AR/'evidence.zip') as z:
        def get(f):
            assert f.endswith(('.json','.csv')) and z.getinfo('isolated/'+f).file_size < 800000
            return z.read('isolated/'+f)
        def read(f):
            return json.loads(get('stack/'+f+'.json'))
        def account(f):
            return list(csv.DictReader(io.StringIO(get('receipts/accounting/'+f+'.csv').decode())))
        assert read('wires')['closing_census'] == {'fused_crt_synthesis.py:emit_closing:unguarded':33}
        data = read('full.resources')
        calls = read('calls')
        order = read('placement')['order']
        slots = account('synthesis_slots')
        charges = account('charge_paths')
    assert len(slots) == 33 and order == json.loads((AR/'RESULTS.json').read_text())['extract_order']
    ledger = {}
    for st,static,cond in [('synthesis',27720,0),('synthesis_return',36102,132)]:
        row, = [s for s in data['stages'] if s['stage']==st]
        assert [row[k] for k in ('entry','peak','exit','static_T','conditional_T')] == [865,889,865,static,cond]
        assert sum(a['static_T'] for a in calls if a['stage']==st) == static
        assert sum(int(a['charged_static']) for a in charges if a['stage']==st) == static
        ledger[st] = {k:row[k] for k in ('entry','peak','exit','static_T','unconditional_T','conditional_T','hmr')}
    cost = collections.Counter()
    for c in calls:
        if c['stage'] != 'synthesis_return':
            continue
        m=re.search(r'npclose.py:(\d+)/_body',c['path'])
        cost[int(m[1]) if m else 0]+=c['static_T']
    assert cost == {0:24948,34:3267,41:1386,48:2772,54:495,55:627,73:1980,81:495,82:132}
    for i,a in enumerate(slots):
        r=34-i
        assert [int(a[k]) for k in ('return_slot','quadratic_node','r','forward','point_products','return_total','extra_static')] == [
            i,order[(i+1)//2],r,42*(r+2),42*r,42*r+338,254]
        assert (a['head_mask_delayed']=='True') == (i in range(15,32,2))
    billed = json.loads((AR/'RESULTS.json').read_text())['official']['stage_means']
    assert billed['synthesis']==27720 and abs(billed['synthesis_return']-36099.93010416667)<1e-8
    return dict(archived_charged_s2_T=billed['synthesis']+billed['synthesis_return'],
                archived_premium_T=billed['synthesis_return']-billed['synthesis'],
                order=order,source_sha256={'fused_crt_synthesis.py':sha(crt),'confluent_ext.py':sha(ce),
                'npclose.py':sha(npcl),'scalar_inverse_phase.py':sha(phase)},ledger=ledger,
                live_qubits=dict(environment=865,adjoint=865+24,conjugate_scaled_half=865+12+12,
                    reciprocal=865+12+6+6,quarter=865+12+6+6,quarter_with_copy=865+12+6+6+6),
                npclose_by_line_and_0_for_points=dict(cost),slots=len(slots),static_pair_T=63822,
                conditional_ideal_mean_pair_T=63822-132/64,delayed=list(range(15,32,2)))

def rank(rows):
    piv={}
    for x in rows:
        while x:
            k=x.bit_length()-1
            if k not in piv:
                piv[k]=x
                break
            x ^= piv[k]
    return len(piv)

def multiply(x,y,b=12,mod=0x1053):
    out=0
    while y:
        if y&1:
            out ^= x
        y >>= 1
        x <<= 1
        if x>>b:
            x ^= mod
    return out

def power(x,n):
    v=1
    while n:
        if n&1:
            v=multiply(v,x)
        x=multiply(x,x)
        n>>=1
    return v

def gf64(x,y):
    return multiply(x,y,6,0x43)

def projection_checks():
    # z is a nonzero K element. Over K the binary coordinate spaces of
    # z, n=N12(z), t=inv(C) are spanned by the respective Frobenius orbits.
    L=(1<<24)-1
    def orbit(e):
        return sorted({(e<<i)%L for i in range(24)})
    X=orbit(1)
    N=orbit(4097)
    C=orbit(4097*65)
    T=orbit(-4097*65)
    assert list(map(len,(X,N,C,T))) == [24,12,6,6]
    assert len(set(X+N+C+T+[0])) == 49
    pairs={(a+b)%L for a,b in itertools.combinations(N,2)}
    assert len(pairs)==66 and set(C)<=pairs
    rest=[0]+X+N+T
    collisions=[(a,b) for a,b in itertools.combinations_with_replacement(rest,2)
                if (a+b)%L in pairs and not (a in N and b in N and a!=b)]
    assert not collisions
    # Independent F12 calculation: all nonzero projections of C have
    # nondegenerate alternating polar rank 12 on n, field basis irrelevant.
    vals=[power(x,65) for x in range(4096)]
    assert len(set(vals))==64 and all(power(x,64)==x for x in vals)
    masks=[]
    hist=collections.Counter()
    image=set(vals)
    for a in range(1,1<<12):
        if not any((a&u).bit_count()&1 for u in image):
            continue
        rows=[sum((((a&(vals[(1<<i)^(1<<j)]^vals[1<<i]^vals[1<<j])).bit_count()&1)<<j)
                  for j in range(12)) for i in range(12)]
        masks.append(tuple(rows))
    hist.update(rank(rows) for rows in set(masks))
    assert hist=={12:63}
    # All nonzero quarter masks force rank six in the coefficient of C.
    ranks=[rank([sum(((m&gf64(1<<j,1<<i)).bit_count()&1)<<j for j in range(6))
                        for i in range(6)]) for m in range(64)]
    assert ranks==[0]+[6]*63
    # A binary linear [14,6,>=6] code would have minimum 6 by Griesmer.
    # Delete the support of a weight-six word. The only words in the
    # kernel are zero and that word. In each other coset, the lighter
    # restriction on the deleted support has weight <=3. The punctured
    # code must thus be [8,5,>=3], contradicting radius-one packing.
    g=lambda d:sum((d+(1<<j)-1)>>j for j in range(6))
    assert g(6)==14 and g(7)>14 and (1+8)*(1<<5)>1<<8
    return dict(orbit_sizes=[len(X),len(N),len(C),len(T)],
                isolated_N_pairs=len(pairs),other_pairs_checked=len(rest)*(len(rest)+1)//2-66,
                collisions=collisions,polar_rank_histogram=dict(hist),
                quarter_mask_rank_histogram=dict(collections.Counter(ranks)),
                nonzero_quarter_masks=2**24-1,griesmer_d6=g(6),griesmer_d7=g(7),
                residual_hamming=[9*32,256],min_products_one_layer=15,
                max_reformation_relief_over_33_ideal_mean_T=495/2**24,
                all_zero_and_inverse_zero_relief_over_33_ideal_mean_T=495/2**30)


# The following imports are isolated CPU word functions, not generators.
sys.path.insert(0,str(R/'council/chair'))
import front as f
from front import p, M, mul, np, I, km, ki, sq

N6=np.asarray([power(i,65) for i in range(4096)],dtype=np.int32)

def swap_if(a,b,flag):
    return np.where(flag,b,a),np.where(flag,a,b)

def start_state(x,e):
    tape=[]
    H,at0,atinf=f.S1(x,e,tape)
    # #76 resets the carry at both first nodes, stores the reciprocal
    # at 3..15, and leaves the direct pivot at 16.
    carry=np.zeros_like(H[0]);carry[0]=1
    for node in range(3,17):
        carry=km(carry,tape[node-1][0])
        if node<16:
            carry=ki(carry)
    lo,hi=carry
    lam,park=swap_if(lo,hi,lo==0)
    assert lam.all()
    # Sequential endnode.py, in squared e coordinates. First chain scale
    # lam, second 1/U. Recover the actual Ui for the F10 scale-in.
    na,da,wa=f.traverse(H,at0,False)
    nb,db,wb=f.traverse(H,atinf,True)
    s=na==0
    na,da=swap_if(na,da,s)
    assert na.all()
    U=mul(na,lam)
    p0,p1=mul(da,I[na]),mul(wa,sq(I[na]))
    n2,d2=swap_if(db^mul(p1,nb),nb,s)
    w2=wb^mul(p0,sq(nb))
    cm=n2==0
    n2,d2=swap_if(n2,d2,cm)
    assert n2.all()
    ui=mul(U,I[n2])
    q0,q1=mul(w2,sq(I[n2])),mul(d2,I[n2])^np.where(s,p1,0)
    p0,q1=swap_if(p0,q1,s)
    p1,q0=swap_if(p1,q0,s)
    h=s&cm;cl=cm^h
    p0,p1=swap_if(p0,p1,cl)
    d0,d1=mul(q0,ui),mul(q1,ui)
    assert not d0[cl].any()
    ui,d0=swap_if(ui,d0,cl)
    D2=ui^mul(p1,d1)
    D0=mul(p0,d0)^mul(2048,np.where(h,D2,0))
    D1=mul(p0,d1)^mul(p1,d0)^np.where(h,D2,0)
    d0,d1=swap_if(d0,d1,s^cl)
    D0,D2=swap_if(D0,D2,s^cl)
    selected=h&~H[18].any(axis=0)
    D0^=np.where(selected,H[17][0],0)
    D2^=np.where(selected,H[17][1],0)
    return H,np.array([d0,d1]),np.array([D0,D1,D2]),[lo,hi,park,lam,U], [lo==0,s,cm,h,cl,selected]+[fl for _,fl in tape]

def native(t,m,rng,stats,capture=False,manual=None):
    if manual is None:
        idealA,idealD,xs,es=p.word_sample(t,m,rng)
    else:
        xs,es=manual
    H,N,D,side,flags=start_state(xs,es)
    N0,D0=N.copy(),D.copy()
    # Generate the forward A=fN+P*D on words, retaining all original
    # heads for the independent sign checks. N,D rotate by public alias.
    for i in range(32,-1,-1):
        k=M.kappa((i+1)//2)
        A=p.pencil(D,H[i])
        A[:-2]^=mul(N,k); A[1:-1]^=N; A[2:]^=N
        N,D=D,A
    assert D[-1].all()
    if manual is None:
        assert np.array_equal(D,mul(idealA,D[-1]))
        assert np.array_equal(N,mul(idealD,D[-1]))
    A,D=D,N
    initial=A,D
    stats['inputs']+=m
    stats['gauge_low_zero']+=int(flags[0].sum())
    stats['nontrivial_escrow']+=int((flags[5]&H[17].any(axis=0)).sum())
    stats['S3_singular']+=int(p.s3(mul(A,I[A[-1]]),collections.Counter()).sum())
    lost=np.zeros(m,dtype=bool)
    got=[]
    alpha,beta=side[3],side[4]  # two nonzero scalars, input dependent
    controls=[]
    norms=[]
    signs=[]
    mismatches=[]
    last=None
    for i in range(33):
        k=M.kappa((i+1)//2)
        a,_=p.divmod2(A,k);d,_=p.divmod2(D,k)
        B,n=p.ratio(a,d,k)
        C=N6[n];z=I[C]
        W=mul(B,CONJ[n])
        q=mul(W,z)
        assert np.array_equal(q,mul(B,I[n]))
        zero=n==0
        assert not a[:,zero].any() and not q[:,zero].any()
        assert np.array_equal(a,km_node(q,d,k))
        assert np.array_equal(B,mul(q,n))
        assert np.array_equal(W,mul(q,C))
        assert np.array_equal(mul(z,C),(n!=0).astype(np.int32))
        assert not z[zero].any()
        if capture:
            # Alternating gauge at the true polynomial interface. Both
            # gauges may depend on the input. Verify the unit scaling.
            assert q.any(axis=0).all() and not zero.any()
            adj2,n2=p.ratio(mul(a,alpha),mul(d,beta),k)
            q2=mul(adj2,I[n2])
            assert np.array_equal(q2,mul(q,mul(alpha,I[beta])))
            assert np.array_equal(n2,mul(sq(beta),n))
            assert np.array_equal(N6[n2],mul(sq(N6[beta]),C))
            assert np.array_equal(mul(adj2,CONJ[n2]),mul(q2,N6[n2]))
        # The three 24-bit target debts and 6-bit inverse debt vanish
        # coefficientwise, independently of the HMR outcomes.
        stats['local_debt_coordinates']+=m*(24*3+6)
        neq=(q!=H[i]).any(axis=0)
        if i not in range(15,32,2):
            assert not neq.any()
        stats['changed_heads_before_ripple']+=int(neq.sum())
        stats['zero_sources']+=int(zero.sum());lost|=zero
        rem,Q=p.divmod2(A^p.pencil(D,q),k)
        assert not rem.any()
        if capture:
            r2,nextN=p.divmod2(mul(A,alpha)^p.pencil(mul(D,beta),q2),k)
            assert not r2.any() and np.array_equal(nextN,mul(Q,alpha))
            alpha,beta=beta,alpha
        if last is not None:
            eligible=(C!=0)&(last[0]!=0)
            if i%2==0:
                assert np.array_equal(last[1],a)
                _,hn=p.ratio(q,q,k)
                assert np.array_equal(last[0],mul(C,N6[hn]))
                stats['same_place_pairs_nonzero']+=int(eligible.sum())
                stats['same_place_pairs_equal_C']+=int((eligible&(C==last[0])).sum())
            # Replace the previous C by the next one without a repair.
            # A single nonzero coefficient mismatch kills this shortcut.
            differs=(last[0]!=C)&last[2].any(axis=0)
            stats['adjacent_changes_quarter_phase']+=int(differs.sum())
            if capture:
                mismatches.append(int(differs.sum()))
        last=C,d,q
        if capture:
            controls.append((d,n,z,a,B))
            norms.append(C)
            signs.extend(W)
        got.append(q)
        A,D=D,Q
    stats['rows_with_zero_sources']+=int(lost.sum())
    # End-node recovery before head_ripple. C-class Q=D/z; other
    # branches have no transported nonzero head on this sample.
    cl=flags[4]
    assert np.array_equal(A[:,~cl],D0[:,~cl])
    assert np.array_equal(D,N0)
    assert not D[0,cl].any() and D[1,cl].all() and not A[0,cl].any()
    carrier=np.where(cl,mul(A[1:],I[D[1]]),0)
    got.append(carrier)
    for i in range(31,14,-2):
        test=~got[i+1].any(axis=0)
        got[i],got[i+2]=swap_if(got[i],got[i+2],test)
    assert all(np.array_equal(a,b) for a,b in zip(got[:33],H))
    assert np.array_equal(mul(got[33][:,cl],D[1,cl]),D0[1:,cl])
    stats['post_ripple_original_head_mask_coordinates']+=m*33*24
    stats['steps']+=m*33
    if capture:
        return affine_witness(H,side,flags,initial,controls,norms,signs,mismatches)

CONJ=np.asarray([power(i,64) for i in range(4096)],dtype=np.int32)
def km_node(x,y,k):
    lo=mul(x[0],y[0])^mul(k,mul(x[1],y[1]))
    hi=mul(x[0]^x[1],y[0]^y[1])^mul(x[0],y[0])
    return np.array([lo,hi])


def affine_witness(H,side,flags,initial,controls,norms,signs,mismatches):
    # All columns are Boolean functions evaluated on the *same* rows.
    # This intentionally allows access to words that never coexist.
    m=len(norms[0])
    def pack(a):
        return int.from_bytes(np.packbits(a,bitorder="little"),"little")
    def columns(seq):
        for v in seq:
            for j in range(12):
                yield pack((v>>j)&1)
    def base():
        yield (1<<m)-1
        for bit in flags:
            yield pack(bit)
        yield from columns(side)
        for pair in initial:
            yield from columns(pair)
        for i,head in enumerate(H):
            yield from columns(head)
            _,h=p.ratio(head,head,M.kappa((i+1)//2))
            yield from columns((h,N6[h],I[N6[h]]))
        for d,n,z,a,b in controls:
            yield from columns([*d,n,z,*a,*b])
    piv={}
    def append(seq):
        for v in seq:
            while v:
                j=v.bit_length()-1
                w=piv.get(j)
                if w is None:
                    piv[j]=v
                    break
                v^=w
        return len(piv)
    base_rank=append(base())
    after_norms=append(columns(norms))
    after_signs=append(columns(signs))
    assert after_norms-base_rank==198 and after_signs-after_norms==792
    assert min(mismatches)>0
    # Public site-dependent rescalings would require a fixed C_i/C_j
    # on two sites of the same parity. Test every such pair.
    ratios=[len(np.unique(mul(norms[i],I[norms[j]])))
            for i,j in itertools.combinations(range(33),2) if i%2==j%2]
    assert len(ratios)==256 and min(ratios)==63
    return dict(rows=m,weight=35,same_parity_pairs=len(ratios),minimum_distinct_ratios=min(ratios),
        alternating_gauge_checks=33*m,upper_bound_T_if_only_suffix_after_adjoint_removed=2*(338-99),rank=base_rank,rank_with_C=after_norms,rank_with_CP=after_signs,
        additional_C_bits=after_norms-base_rank,additional_CP_bits=after_signs-after_norms,
        adjacent_wrong_phase_rows=mismatches,
        controls='1, flags, side scales, final A,D, every head and its two norms and inv0(norm6), every d,n,t,a,B')


def historical():
    hist=AR.parent/'dqi_astra63_s3_and_singular_q889'/'pencil'
    records=json.loads((hist/'tmp/controls.json').read_text())
    records+=[w['case'] for w in json.loads((hist/'receipts/extra63.json').read_text())]
    ids=[(row['batch'],row['lane']) for row in records]
    assert len(set(ids))==len(ids)==14
    for name in ('cases63.json','additional76.json'):
        for row in json.loads((SRC/name).read_text()):
            orig,=[w for w in records if (w['batch'],w['lane'])==(row['batch'],row['lane'])]
            assert all(orig[k]==v for k,v in row.items())
    stats=collections.Counter()
    for row in records:
        # The only inputs here are archived word witnesses. Cross-check
        # the reconstruction against all seventy shifted moments.
        model=p.d.trace(row,p.places())
        assert model['rt'].startswith('ret_ok') and model['place'][0]=='ok'
        a,d=model['Df'],model['Nf']
        deriv=f.v.C.deriv(a)
        xs=[x for x in range(1,4096) if not M.peval(a,x)]
        es=[M.div(M.peval(d,x),M.mul(M.peval(deriv,x),int(f.XU[x]))) for x in xs]
        assert len(xs)==row['weight'] and min(es)>0
        assert list(M.syndromes(dict(zip(xs,es)))[1:])==row['shifted']
        manual=np.array(xs,dtype=np.int32)[:,None],np.array(es,dtype=np.int32)[:,None]
        native(len(xs),1,None,stats,manual=manual)
    witnesses=json.loads((R/'council/chair/zero_witnesses.json').read_text())
    zero=collections.Counter()
    for rec in witnesses.values():
        native(rec['weight'],1,None,zero,manual=(np.array(rec['label_x'],dtype=np.int32)[:,None],
                                        np.array(rec['value'],dtype=np.int32)[:,None]))
    assert zero['rows_with_zero_sources']==len(witnesses)
    return dict(historical_singular_ids=ids,counts=dict(stats),
                previous_zero_witnesses=dict(zero),zero_witness_slots=list(map(int,witnesses)))

def weighted():
    seed=0x76D310
    n=102400
    rng=np.random.default_rng(seed)
    hist=np.bincount(rng.choice(36,size=n,p=p.weights()),minlength=36)
    assert not hist[:19].any()
    stats=collections.Counter()
    for t,count in enumerate(hist):
        for start in range(0,int(count),4096):
            native(t,min(4096,int(count)-start),rng,stats)
    assert stats['inputs']==n and stats['steps']==n*33
    assert stats['S3_singular']==0
    return dict(seed=seed,weights=hist.tolist(),counts=dict(stats))

def main():
    report={'archive':archived(),'HMR_obstruction':projection_checks(),'candidate_T':None,'net_saved_T':None,
            'build_eligible':False,'scope':'Algebra and isolated S2 word model. No circuit or verifier.'}
    report['historical']=historical()
    report['weighted']=weighted()
    print('weighted',report['weighted']['counts'],flush=True)
    stats=collections.Counter()
    report['affine_witness']=dict(seed=7633,**native(35,7168,np.random.default_rng(7633),stats,True),counts=dict(stats))
    assert not stats['zero_sources'] and not stats['S3_singular']
    report['sha256_check_py']=sha((HERE/'check.py').read_bytes())
    (HERE/'receipt.json').write_text(json.dumps(report,indent=2,sort_keys=True)+'\n',encoding='utf-8')
    print(report['HMR_obstruction'],report['affine_witness']['rank_with_CP'])

if __name__=='__main__':
    main()

