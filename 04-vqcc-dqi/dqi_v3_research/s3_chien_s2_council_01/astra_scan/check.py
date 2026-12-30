# SPDX-License-Identifier: Apache-2.0
"""Single-process word study of #76's Chien call. Never emits a circuit."""
from pathlib import Path
from collections import Counter
import hashlib, itertools, json, os, sys, zipfile

assert __debug__ and sys.flags.isolated and sys.dont_write_bytecode
assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
here = Path(__file__).resolve().parent
assert Path.cwd() == here and here.name == "astra_scan" and Path(os.environ["TEMP"]) == here
root = here.parents[1]
src = root / "source76"
hist = root.parent / "dqi_astra76_grandfusion_q889"
sys.path.insert(0, str(src))
import numpy as np
import trace_plan as tp  # Only public field/geometry and parity plan. No generator.

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def get_json(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))

ar = get_json(hist / "RESULTS.json")
N, W, CHECKS = len(tp.SCAN), 14, ar["chien"]["closures"]
T = ar["official"]["stage_means"]["chien"]
assert (N, len(set(tp.SCAN)), CHECKS, 11*N) == (4026,4026,259,44286)
assert 0 not in tp.SCAN
Q0 = next(row["entry"] for row in get_json(root/"audit/budget.json")["VERIFIED"]["stages"] if row["stage"]=="chien")
assert Q0 + W + 10 == ar["Q"] == 889
xs = tuple(tp.SCAN[:107])

def source_contract():
    ctrl = (src / "dynamic55.py").read_text()
    assert "W=14" in ctrl and "_selected_parity_ccz(b,lad[9],d[11],[v],m)" in ctrl
    assert "11*(4026-|Z|)-259+rank(H[:,Z])" in (src/"trace_scan.py").read_text()
    vendor = {}
    with zipfile.ZipFile(src/"vendor/dqi_source.zip") as z:
        for name, need in [("adaptive_gauge64.py","len(D) == 36 and len(K) == 35"),
                           ("narrow_field130.py","builder.ccz(first, second, wires[0])")]:
            p, = [v for v in z.namelist() if v.endswith("/"+name)]
            assert z.getinfo(p).file_size < 200000
            s = z.read(p)
            assert need in s.decode()
            vendor[p] = hashlib.sha256(s).hexdigest()
    emits, closes, rows = tp.plan()
    assert len(rows) == CHECKS and len({a for a,*_ in rows}) == CHECKS
    assert sum(i>=0 for i in closes) == CHECKS
    events=[0]*(N+1)
    for a,b,_,weight in rows:
        assert weight>=107 and b-a>=106
        events[a]+=1
        events[b]-=1
    assert max(itertools.accumulate(events))==W
    return dict(scan_points=N, original_rows=len(rows), original_weight_min=min(r[3] for r in rows),
                original_cut_sum=sum(b-a for a,b,*_ in rows), peak_across_cuts=W,
                entry_Q=Q0,ladder=10,peak_Q=Q0+24,static_T=N*11,charged_residual_T=T,
                vendor_text=vendor,files={f:sha(src/f) for f in (
                "trace_plan.py","trace_scan.py","dynamic55.py","charge_trace.py","best_v6_perm.json")})

# Independent GF(2^12) tables. log(0) = sentinel for vectorized multiplication.
g = 1
exp = np.zeros(16385,dtype=np.int32)
lg = np.full(4096,8192,dtype=np.int32)
for i in range(4095):
    assert lg[g]==8192
    exp[i]=exp[i+4095]=g
    lg[g]=i
    g = (g<<1) ^ (0x1053 if g & 2048 else 0)
assert g==1
def mul(x,y):
    return exp[lg[x]+lg[y]]
def inv(x):
    assert np.all(np.asarray(x)!=0)
    return exp[4095-lg[x]]
def cube(x):
    return mul(x,mul(x,x))
F = np.arange(4096,dtype=np.int32)
PAR = np.array([int(a).bit_count() & 1 for a in F],dtype=np.int32)
TR = np.zeros_like(F)
g = F
for h in range(12):
    TR ^= g
    g = mul(g,g)
assert np.array_equal(g,F) and TR.max()==1
assert set(np.bincount(TR))=={2048}
assert {sum(int(TR[mul(t,1<<j)])<<j for j in range(12)) for t in range(4096)} == set(range(4096))

def support_span(pairs):
    """Consecutive powers in the moment test after a cyclic Frobenius shift."""
    best = -1
    for shift in range(12):
        top = 0
        for bit,degree in sorted((((k+shift)%12),bound) for k,bound in pairs):
            if (1<<bit) > top+1:
                break
            top += degree << bit
        else:
            best=max(top,best)
    return best

def spectral():
    table={}
    exceptions=[]
    for mask in range(1,4096):
        bits=[i for i in range(12) if (mask>>i)&1]
        d=len(bits)
        row=table.setdefault(d,dict(D_powers=0, min_consecutive_D=10**7, min_consecutive_with_bit=10**7))
        row["D_powers"]+=1
        pairs=[(i,35) for i in bits]
        top=support_span(pairs)
        if top<0:
            exceptions.append(mask)
        else:
            row["min_consecutive_D"]=min(row["min_consecutive_D"],top+1)
        # B(D)*b, b=Tr(mu*K): every K conjugate has nonzero multiplier.
        # Take the strongest K conjugate. Keep the 2^j exponent independent
        # of D even when their bit indices coincide.
        mt=max(support_span(pairs+[(j,34)]) for j in range(12))
        row["min_consecutive_with_bit"]=min(row["min_consecutive_with_bit"],mt+1)
    assert exceptions == [65<<i for i in range(6)]
    assert sum(v["D_powers"] for v in table.values())==4095
    assert all(row["min_consecutive_D"]>=35*((1<<d)-1)+1 for d,row in table.items())
    bounds={}
    for d in range(2,14):
        cuts=min(table[d]["min_consecutive_D"] if d<13 else 10**8,
                 table[d-1]["min_consecutive_with_bit"])
        assert cuts >= 106*(d-1) and (d<7 or cuts>=N)
        bounds[d]=dict(min_cuts=cuts, min_points=cuts+1 if cuts<N else None,
                       impossible_on_scan=cuts>=N, credit_at_most=d-1)
    # Stronger interface, arbitrary quadratic functions of BOTH field words.
    # Gap zero within one word is linear. Gap zero across words is exceptional.
    full={}
    for label,A,B in [("DD",35,35),("KK",34,34),("DK",35,34)]:
        mins=[]
        for gap in (range(12) if label=="DK" else range(1,12)):
            top=support_span([(0,A),(gap,B)])
            if top<0:
                assert gap==6
                top=3*min(A,B)  # proven in REPORT, stressed by norm_probes
            mins.append(top+2)
            assert top+2>=104 or (label=="DK" and gap==0 and top==69)
        full[label]=mins
    return dict(counts_by_D_weight=table, opposite_bit_exceptions=exceptions,
                selected_bit_degree_bounds=bounds, full_quadratic_min_points_by_gap=full)

def budgets():
    # The rank loss in the incumbent is <= min(z,259). Extra charged sites
    # cannot help in the selected-bit bound (each new site costs >=1).
    zmax=(11*N-CHECKS-T)/10
    assert 0<zmax<7
    # Alternative contract: D[35] fixed. Local translation by its contribution
    # does not change degrees. Semantically independent nonzero root-values
    # for every split monic locator give the same identities up to degree six.
    assert 4095-(35-1) > sum(1<<j for j in range(6,12))
    assert 69-2*W==41 and 34*W/41+W<103
    for r in range(2,7):
        assert 34*((1<<r)-1)+1 >= 103*(r-1)
    out={}
    for q in (13,14,15,19,20):
        byholes=[q*max(0,N-z-1)//106-max(0,CHECKS-z) for z in range(N+1)]
        out[q]=dict(no_holes_net_cap=byholes[0], all_masks_net_cap=max(byholes),
                    at_z=byholes.index(max(byholes)),remaining_of_24=24-q,
                    archived_mean_net_cap=q*(N-1)/106-CHECKS+(1-q/106)*zmax)
    assert out[14]["all_masks_net_cap"]==497
    assert out[19]["archived_mean_net_cap"]<500<=out[20]["archived_mean_net_cap"]
    # Windows of length 70 carry no internal relation. Within the <=102
    # noninitial sites of a short row, at most 2W sites can receive a bit.
    assert 70-2*W==42
    # Short rows consume >=42 sites with a positive surcharge. They share
    # each noninitial site at most W times (the cut immediately before it).
    assert 33*W//42==11 and 33*W%42==0
    fullcap=W*(N-1)/103-CHECKS+(1-W/103)*zmax
    assert fullcap<500
    return dict(upper_mean_holes=zmax, selected_bit=out,
                quadratic_full_K=dict(upper_gross_T_no_holes=W*(N-1)//103,
                                      upper_mean_net_T=fullcap,
                                      min_penalty_sites_per_short_row=70-2*W,
                                      monic_min_penalty_sites=69-2*W,
                                      monic_upper_mean_net_T=fullcap,
                                      surcharge_coefficient=103-11-W),
                block_witness=dict(T_all_active=11*107-1, helper_count=11,
                                   peak_if_separate_scan=Q0+11, disjoint_checks=N//107,
                                   T_full_scan_all_active=11*N-N//107,
                                   regression_all_active=CHECKS-N//107))

def tri_ok(t):
    x,y,z=t
    return (int(lg[x^y])-int(lg[x^z]))%65!=0

def triples(us):
    """Split distinct affine plane points into triples not on a GF64 line."""
    v=list(us)
    assert len(v) in (3*34,3*35) and len(set(v))==len(v)
    while len(v)>6:
        r=len(v)//3
        best=[]
        for a in v:
            groups={}
            for b in v:
                if a!=b: groups.setdefault(int(lg[a^b])%65,[a]).append(b)
            line=max(groups.values(),key=len)
            if len(line)>len(best):best=line
        assert len(best)<=2*r
        tri=[best[0],best[1],next(t for t in v if t not in best)]
        assert tri_ok(tri)
        yield tri
        v=[t for t in v if t not in tri]
    for tri in itertools.combinations(v,3):
        other=[t for t in v if t not in tri]
        if tri_ok(tri) and tri_ok(other):
            yield tri
            yield other
            return
    raise AssertionError("unpartitioned")

def norm_probes():
    # A cardinal polynomial of bidegree (h,h) separates one evaluation
    # from 3h others. Stress the line bound by using 64 collinear points.
    conj=F
    for _ in range(6):conj=mul(conj,conj)
    sub=list(map(int,F[conj==F]))
    assert len(sub)==64 and 2 not in sub
    tests=0
    for h in (34,35):
        for target in (0,xs[0],xs[-1]):
            actual=[int(inv(u^target)) for u in xs if u!=target]
            others=[u^2 for u in sub]+[u^4 for u in sub]
            for us in (actual[:3*h],others[:3*h]):
                zz=np.array([target]+[target^int(inv(x)) for x in us],dtype=np.int32)
                assert len(set(zz))==3*h+1
                product=np.ones_like(zz)
                for tri in triples(us):
                    # Fit u^65 = a + b*u + c*u^64 at the three points.
                    u,v,w=tri
                    nv=mul(v,conj[v]) ^ mul(u,conj[u])
                    nw=mul(w,conj[w]) ^ mul(u,conj[u])
                    den=mul(v^u,conj[w^u]) ^ mul(w^u,conj[v^u])
                    b=mul(inv(den),mul(nv,conj[w^u]) ^ mul(nw,conj[v^u]))
                    c=mul(inv(den),mul(nv,w^u) ^ mul(nw,v^u))
                    a=mul(u,conj[u]) ^ mul(b,u) ^ mul(c,conj[u])
                    x=zz^target
                    ph=1 ^ mul(a,mul(x,conj[x])) ^ mul(b,conj[x]) ^ mul(c,x)
                    product=mul(product,ph)
                assert product[0]==1 and not product[1:].any()
                tests+=1
    return dict(cardinal_polynomials=tests, max_collinear_others=64, degrees=[34,35], errors=0)

def weights(pts):
    # Leading coefficient of interpolation on arbitrary, distinct abscissae.
    p=np.asarray(pts,dtype=np.int32)
    a=np.ones_like(p)
    for x in p:
        a=mul(a,np.where(x==p,1,x^p))
    w=inv(a)
    seq=[]
    v=w
    for _ in p:
        seq.append(int(np.bitwise_xor.reduce(v)))
        v=mul(v,p)
    assert seq==[0]*(len(p)-1)+[1]
    return w

def chart(c):
    # The polar form fixes distinct AND factors. Negation contributes a
    # linear term plus one constant per pair, folded into the accumulator.
    values=TR[mul(c,cube(F))]
    rows=[sum(int(values[(1<<i)^(1<<j)]^values[1<<i]^values[1<<j])<<j for j in range(12))
          for i in range(12)]
    basis=[]
    while any(rows):
        i=next(i for i,row in enumerate(rows) if row)
        j=(rows[i]&-rows[i]).bit_length()-1
        a,b=rows[i],rows[j]
        basis.extend((a,b))
        rows=[r^((a>>k&1)*b)^((b>>k&1)*a) for k,r in enumerate(rows)]
    num=len(basis)//2
    assert num in (5,6)
    # Complete the symplectic part to an invertible linear change of coordinates.
    piv={}
    for x in list(basis)+[1<<i for i in range(12)]:
        y=x
        while y:
            j=y.bit_length()-1
            if j in piv:
                y^=piv[j]
            else:
                piv[j]=y
                if len(piv)>2*num:basis.append(x)
                break
    assert len(basis)==12
    bits=np.stack([PAR[F&v] for v in basis])
    w=np.sum(bits*(1<<np.arange(12))[:,None],axis=0)
    assert np.unique(w).size==4096
    neg=1^bits
    pairs=neg[0:2*num:2] & neg[1:2*num:2]
    fix=values ^ np.bitwise_xor.reduce(pairs,axis=0) ^ (num&1)
    corrections=np.empty_like(F)
    corrections[w]=fix
    mask=sum(int(corrections[1<<i])<<i for i in range(12))
    assert np.array_equal(PAR[w & mask],fix)
    return values, num, neg, bits, w, mask, basis

def cell(c,closing):
    values,num,neg,bits,w,mask,basis=chart(c)
    zero=np.zeros_like(w,dtype=np.int32)
    # On a closure, the previous 106 emissions equal the current trace.
    # Otherwise use an arbitrary spectator accumulator. The outgoing XOR
    # is tested once; its value is independent of every deletion outcome.
    acc=values.copy() if closing else PAR[F&173].copy()
    before=acc.copy()
    state=[]
    paid=0
    def push(x,y,r):
        state.append((x,y,r))
        return r
    parts=[]
    for j in range(num):
        x,y=neg[2*j:2*j+2]
        if closing and j==num-1:
            prod=acc ^ PAR[w&mask] ^ (num&1)
            for bit in parts:prod^=bit
            acc=zero.copy()
        else:
            prod=x&y
            paid+=1
        parts.append(push(x,y,prod))
    if not closing:
        acc ^= PAR[w&mask] ^ (num&1)
        for t in parts:acc^=t
        assert np.array_equal(acc,before^values)
    else:assert not acc.any()
    controls=parts+list(neg[2*num:])
    left=controls[0]
    for other in controls[1:-1]:
        left=push(left,other,left&other)
        paid+=1
    assert len(state)==10 and paid+1==11-int(closing)
    for selected in (0,1):
        phase=left & controls[-1] & selected
        assert np.array_equal(phase,(F==0)&selected)
    # Each independent HMR coefficient is target XOR left*right.
    # The target is reset and the correction is a CZ conditioned on its bit.
    for a,b,target in reversed(state):
        assert not (target^(a&b)).any()
    assert np.array_equal(neg^1,bits) and np.unique(w).size==4096
    return num*2,mask,basis

def witness():
    lam=weights(xs)
    assert len(xs)==107
    omitted=weights(xs[:-1])
    # Exact negative control. For 106 points and D(X)=a X^35 the field
    # checksum is a^3, so at least one choice must flip the binary trace.
    a=next(int(t) for t in F if TR[cube(t)])
    field_sum=np.bitwise_xor.reduce(mul(omitted,cube(mul(a,exp[(35*lg[list(xs[:-1])])%4095]))))
    assert field_sum==cube(a) and TR[field_sum]==1
    counts=Counter()
    for c in lam:
        for mode in (False,True):
            rank,mask,basis=cell(c,mode)
            if mode:counts[rank]+=1
    assert sum(counts.values())==107
    # Count distinct coefficients without changing field basis or point order.
    return dict(positions_in_source=[0,106],lambda_values=lam.tolist(),
                distinct_lambda=len(set(map(int,lam))),rank_counts=dict(counts),
                leading_moments_zero=106, next_moment=1,
                checks_broken_by_shortening=dict(length=106,D_35=a,binary_sum=1),
                chart_count=107,chart_word_tests=107*4096*2,point_phase_tests=107*4096*2*2,
                hmr_zero_coefficients=107*4096*2*10,hmr_bits_per_cell=10,
                both_branches=("emit","close"),last_basis=basis,last_affine_mask=mask,
                local_errors=0),lam

def parity_route():
    # A symbolic row per quantum wire, all masks in parallel. For the zero
    # classical mask the phase is disabled. A fixed mask routes linearly.
    view=np.arange(4096, dtype=np.int32)
    wires=np.broadcast_to((1<<np.arange(12,dtype=np.int32))[:,None],(12,4096)).copy()
    old=wires.copy()
    mbits=np.array([(view>>i)&1 for i in range(12)])
    before=mbits.copy()
    swaps=[]
    def exchange(i,col):
        for a in (wires,mbits):
            tmp=(a[0]^a[i])*col
            a[0]^=tmp
            a[i]^=tmp
    for i in range(1,12):
        swaps.append(mbits[i].copy())
        exchange(i,swaps[-1])
    for i in range(1,12):
        wires[0]^=wires[i]*mbits[i]
    assert np.array_equal(wires[0]*mbits[0],view)
    for i in range(11,0,-1):
        wires[0]^=wires[i]*mbits[i]
    for i in range(11,0,-1):
        exchange(i,swaps[i-1])
    assert np.array_equal(wires,old) and np.array_equal(mbits,before)
    return dict(masks=4096, independent_inputs=12, inactive=1, restoration_errors=0)

def replay(lam):
    # Same seed, batch sizes, weights, ordered positions and nonzero labels
    # as council/chair/front.py. projective is imported only for its public
    # word sampler. It does not execute its main or write to the chair folder.
    sys.path.insert(0,str(root/"council/chair"))
    import projective as p
    assert tuple(ar["extract_order"])==p.d.order
    assert list(p.places())==ar["converter_places"]
    assert np.array_equal(exp[:4095],p.E[:4095])
    grid=np.array(xs,dtype=np.int32)[:,None]
    def verify(D):
        assert D.shape[0]==36
        y=np.zeros((len(xs),D.shape[1]),dtype=np.int32)
        for coeff in reversed(D):
            y=mul(y,grid)^coeff
        vec=mul(lam[:,None],cube(y))
        assert not np.bitwise_xor.reduce(vec,axis=0).any()
        assert np.array_equal(np.bitwise_xor.reduce(TR[vec[:-1]],axis=0), TR[vec[-1]])
        return y
    seed=0x76D310
    n=102400
    rng=np.random.default_rng(seed)
    histo=np.bincount(rng.choice(36,size=n,p=p.weights()), minlength=36)
    assert not histo[:18].any()
    total=roots=endpoint=0
    digest=hashlib.sha256()
    for t,count in enumerate(histo):
        for start in range(0,int(count),4096):
            size=min(4096,int(count)-start)
            D,_,locations,values=p.word_sample(t,size,rng)
            assert values.min()>0
            y=verify(D)
            zeros=int(np.count_nonzero(y==0))
            assert zeros==int(np.isin(locations,grid[:,0]).sum())
            endpoint+=int((y[-1]==0).sum())
            roots+=zeros
            digest.update(D.astype("<u2").tobytes())
            total+=size
    assert total==n and endpoint>0
    # Only the small archived word-model text. No salts are replayed or used.
    with zipfile.ZipFile(hist/"evidence.zip") as arch:
        key="audit/ranks76.json"
        assert arch.getinfo(key).file_size<100000
        buf=arch.read(key)
        info=json.loads(buf)
    assert info["order"]==ar["extract_order"] and info["places"]==ar["converter_places"]
    cases=info["cases"]
    required=get_json(src/"cases63.json")+get_json(src/"additional76.json")
    def key(r):return r["origin"],r["batch"],r["lane"]
    assert len(cases)==len({key(r) for r in cases})==14 and len(required)==12
    assert {key(r) for r in required} < {key(r) for r in cases}
    more=sorted((r["batch"],r["lane"]) for r in cases if key(r) not in {key(q) for q in required})
    assert more==[(4,255),(101,98)]
    for case in cases:
        for period,delta in [("before",1),("after",0)]:
            a=case[period]["matrix"]
            assert a["shape"][1]-a["rank"]==delta
    loc=np.array([r["word_model"]["Df"] for r in cases],dtype=np.int32).T
    y=verify(loc)
    for j in range(len(cases)):
        assert all(p.M.peval(list(map(int,loc[:,j])),x)==int(y[i,j]) for i,x in enumerate(xs))
    return dict(distribution="w_k squared, projective.word_sample; D only, monic",
                seed=seed, n=total,weights=histo.tolist(), digest_D_by_batch=digest.hexdigest(),
                evaluated_points=107, roots_within_block=roots, closing_roots=endpoint,
                historical_Df=len(cases),source_manifests=len(required),extra_archive_cases=more,
                historical_source_sha256=hashlib.sha256(buf).hexdigest(),
                historical_sites=dict(Counter(r["stage"] for r in cases)),
                mismatch=0, scope="weighted and historical D evaluations, no S3, full circuit or official replay")


def mixed():
    # 71 points suffice for sum Tr(c D K) since deg(DK)<=69. This uses
    # ALL K coordinates, despite a single selected bit at the phase.
    short=xs[:71]
    c=weights(short)
    dual=np.zeros(4096,dtype=np.int32)
    for j in range(12):dual ^= TR[mul(F,1<<j)]<<j
    assert np.unique(dual).size==4096
    # For arbitrary mask b=Tr(t K), choose e=t/c (nonzero), w=D/e,
    # kappa_j=Tr(2^j t K). Check all t!=0 simultaneously on a K basis.
    masks=F[1:]
    t=np.argsort(dual)[masks]
    assert np.array_equal(dual[t],masks)
    for coeff in c:
        e=mul(t,inv(coeff))
        assert np.array_equal(mul(e,coeff),t) and e.min()>0
    # The entries of each symbolic vector below are linear functionals
    # of ALL 12 free kappa bits; zero vectors prove all 4096 values.
    w=F.copy()
    # Emit with eleven CCX into the accumulator plus one shared AND.
    first=w&1
    emitted=first.copy()
    for j in range(1,12):emitted ^= w&(1<<j)
    assert np.array_equal(emitted,w)
    phase_layers=0
    for closing in (False,True):
        entry=(w if closing else first) ^ 1  # XOR kappa_0
        # The nine internal ANDs use only w_1..w_10. The final CCZ
        # uses the last product, NOT w_11, and entry.
        bits=(1^((w[None,:]>>np.arange(1,12)[:,None])&1))
        products=[]
        cur=bits[0]
        for x in bits[1:-1]:
            products.append((cur,x,cur&x))
            cur=products[-1][2]
        assert len(products)==9
        phase=(cur&bits[-1])*entry
        assert np.array_equal(phase,(w==0).astype(np.int32))
        for a,b,y in reversed(products):assert not (y^(a&b)).any()
        raw=entry^1
        correction=first if not closing else emitted
        # On closure use sum of 12 CZ controlled by one HMR bit.
        assert not (raw^correction).any()
        phase_layers+=1
    # One missing point is unsound for this identity as well.
    shorter=weights(short[:-1])
    points=np.array(short[:-1])
    a=int(t[0])
    u=exp[(35*lg[points])%4095]
    v=mul(a,exp[(34*lg[points])%4095])
    assert TR[a]==1
    assert np.bitwise_xor.reduce(TR[mul(shorter,mul(u,v))])==1
    # A separate field-word regression, including K not obtainable from a
    # particular syndrome. The equation is polynomial and holds for all K.
    rng=np.random.default_rng(763571)
    loc=rng.integers(0,4096,size=(36,512),dtype=np.int32)
    key=rng.integers(0,4096,size=(35,512),dtype=np.int32)
    select=rng.integers(1,4096,size=(71,512),dtype=np.int32)
    def evaluate(poly):
        y=np.zeros((71,512),dtype=np.int32)
        for a in reversed(poly):y=mul(y,np.array(short)[:,None])^a
        return y
    D,K=evaluate(loc),evaluate(key)
    alpha=np.argsort(dual)[select]
    ww=mul(D,mul(c[:,None],inv(alpha)))
    kap=dual[mul(alpha,K)]
    q=TR[mul(c[:,None],mul(D,K))]
    assert np.array_equal(q,PAR[ww&kap])
    assert np.array_equal(kap&1,PAR[select&K])
    assert not np.bitwise_xor.reduce(q,axis=0).any()
    assert np.array_equal((q[-1]^(kap[-1]&1))*(ww[-1]<2),(D[-1]==0)*PAR[select[-1]&K[-1]])
    return dict(positions_in_source=[0,70], min_points=71, leading_moments_zero=70,
                rank_binary_polar=24, mask_count=4095, symbolic_kappa_bits=12,
                normalized_word_pairs=phase_layers*4096*4096, hmr_bits_per_cell=10,
                empirical_arbitrary_DK_pairs=512,endpoint_T=10, open_T=22,
                total_T=70*22+10, excess_over_plain_71=70*22+10-71*11,
                peak_helpers=11, negative_control_70=dict(D_35=1,K_34=a,binary_sum=1),
                lambda_values=c.tolist(), errors=0)

def main():
    report=dict(contract=source_contract(),spectral=spectral(),cost=budgets(),
                norm=norm_probes())
    report["witness"],lam=witness()
    report["routing"]=parity_route()
    report["mixed"]=mixed()
    report["pilot"]=replay(lam)
    report["script_sha256"]=sha(Path(__file__))
    Path("receipt.json").write_text(json.dumps(report,indent=2)+"\n", encoding="utf-8")
    print({k:v for k,v in report["witness"].items() if k!="lambda_values"})
    print(report["cost"])
    print(report["pilot"])
    print({k:v for k,v in report["mixed"].items() if k!="lambda_values"})

if __name__=="__main__":
    main()

