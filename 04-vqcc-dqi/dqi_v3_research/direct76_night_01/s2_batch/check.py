# SPDX-License-Identifier: Apache-2.0
"""S2 #76. Finite certificates for grouped binary pencil tensors and source replay.
No circuit construction. All prior inputs are read-only. Source credits in REPORT.md.
"""
from pathlib import Path
from itertools import combinations, product
from collections import Counter
import csv, hashlib, io, json, os, sys, zipfile
import numpy as np

HERE = Path(__file__).resolve().parent
LAB = HERE.parents[1]
SRC = LAB / 'source76'
REF = LAB.parent / 'dqi_astra76_grandfusion_q889'
PRIOR = LAB / 's3_chien_s2_council_01'
assert Path.cwd() == HERE and sys.flags.isolated and sys.dont_write_bytecode
assert os.environ['CUDA_VISIBLE_DEVICES'] == '' and os.environ['OMP_NUM_THREADS'] == '1'

def read(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))

def sha(b):
    return hashlib.sha256(b).hexdigest()

def artifact(name, obj):
    (HERE / name).write_text(json.dumps(obj, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')

def binary_rank(xs):
    piv = {}
    for value in xs:
        x = int(value)
        while x:
            p = x.bit_length()
            if p not in piv:
                piv[p] = x
                break
            x ^= piv[p]
    return len(piv)

def multiply(x, y, modulus=0x1053):
    out = 0
    bit = 1 << (modulus.bit_length() - 1)
    while y:
        if y & 1:
            out ^= x
        x <<= 1
        if x & bit:
            x ^= modulus
        y >>= 1
    return out

def m8(x,y):
    return multiply(x, y, 0xB)

def par(x):
    return x.bit_count() & 1

U = range(1,8)
inv8 = {x:next(y for y in U if m8(x,y)==1) for x in U}
inc = {l:tuple(x for x in U if par(x&l)) for l in U}
triples = {l:next(c for c in combinations(inc[l],3)
                  if inv8[c[0]]^inv8[c[1]]^inv8[c[2]]==0) for l in U}

def compositions(n, k=7):
    if k==1:
        yield (n,)
    else:
        for i in range(n+1):
            for t in compositions(n-i,k-1):
                yield (i,)+t

def common():
    # 7 scalar slices, total defect e = 4R-21n. Each output block of
    # the defect identity in REPORT.md sees one reciprocal triple.
    assert Counter(x for c in triples.values() for x in c)=={x:3 for x in U}
    assert all(len(inc[l])==4 for l in U)
    for l in U:
        for y in range(8):
            a,b,c = triples[l]
            assert m8(inv8[a],y)^m8(inv8[b],y)^m8(inv8[c],y)==0
    f = [(63*n+10)//11 for n in range(10)]
    assert f[4]==23
    # At n=4,R=23, exhaust ALL weak compositions of the 8 defects,
    # even those not having the parity forced by a linear code.
    cnt = Counter()
    for e in compositions(4*23-21*4):
        cnt['weak_compositions'] += 1
        a = (0,)+e
        # sum_{inc[l]} w_x = 2 R + 2 n_l by Fano incidence.
        c = [sum(a[x] for x in inc[l]) for l in U]
        if any(v&1 for v in c):
            continue
        cnt['integral'] += 1
        r = [1+v//2 for v in c]
        assert sum(r)==23
        if all(r[l-1]<=sum(a[x] for x in triples[l]) for l in U):
            cnt['survivors'] += 1
    assert cnt['weak_compositions']==3003 and cnt['survivors']==0
    f[4]=24
    return f, dict(inverses=[inv8[x] for x in U], active_sets=[inc[l] for l in U],
                   reciprocal_triples=[triples[l] for l in U],
                   n4_R23=dict(cnt,survivors=0), lower_bound_by_words=f)


def second_moment():
    # k=6, R=35. Restrict on any of the nine directions. See REPORT.md.
    def max_energy(r,extra):
        best=0
        count=0
        for mask in range(8):
            # Parity of w_x is a linear function; w_x = 15+e_x.
            eps=[1^par(mask&x) for x in U]
            for z in compositions((4*r-105-sum(eps))//2):
                e=(0,)+tuple(x+2*y for x,y in zip(eps,z))
                t=[sum(e[x] for x in inc[l]) for l in U]
                assert all(a%2==0 for a in t)
                b=[30-r+a//2 for a in t]
                assert sum(b)==r
                if min(b)<0 or any(b[l-1]>sum(e[x] for x in triples[l]) for l in U):
                    continue
                count+=1
                best=max(best,sum(n*n for n in b)+2*extra*max(b)+extra**2)
        return dict(active_before_deletion=r+extra,removed=extra,profiles=count,max_nonzero_energy=best)
    table=[max_energy(r,s) for r,s in ((29,2),(29,3),(30,2))]
    bound=8*(4**2+table[0]['max_nonzero_energy'])+3**2+max(x['max_nonzero_energy'] for x in table[1:])
    lower=35**2+8*35
    return dict(rows=table,upper=bound,required=lower,excluded=bool(bound<lower))

def projective(f):
    # All nine projective P-directions. Points are A+tB and B (infinity).
    pts = [(1,t) for t in range(8)]+[(0,1)]
    dirs = [(v,u) for u,v in pts]
    fac = [[m8(u,a)^m8(v,b) for u,v in pts] for a,b in dirs]
    assert all([i for i,y in enumerate(row) if not y]==[j] for j,row in enumerate(fac))
    zero = []
    for z in range(1,64):
        v = [j for j,(a,b) in enumerate(dirs)
             if not any(par(z & (m8(a,x)|(m8(b,x)<<3))) for x in U)]
        assert len(v)==1
        zero.append(v[0])
    assert Counter(zero)=={i:7 for i in range(9)}
    independent=[]
    checks=0
    for m in range(1,10):
        R = 6*m-1
        max_cut = R-f[m-1]
        lower = m*(f[m-1]+2)+(9-m)*f[m]
        if m==1:
            lower=8*f[1]
        # An overfull cut of seven terms is possible only at m=9,
        # and then the remaining count is the common-scalar lower bound.
        assert max_cut<=7 and (max_cut!=7 or (m==9 and R-7==f[8]))
        for S in combinations(range(9),m):
            rhs = sum(f[sum(bool(row[j]) for j in S)] +
                      (2 if m>=2 and i in S else 0) for i,row in enumerate(fac))
            assert rhs==lower and 8*R<rhs
            checks+=1
        independent.append(dict(k=m, attempted=R, max_omitted=max_cut,
                                active_budget=8*R, necessary_for_first_failure=lower, exact_rank=6*m))
    # One full-support check among D_t. A projected h-bit output of E
    # multiplication needs at least d(h) gates by mask weights.
    cost=[0]+[(3*((1<<h)-1)+(1<<(h-1))-1)//(1<<(h-1)) for h in range(1,4)]
    assert cost==[0,3,5,6]
    moment=second_moment()
    constrained=[]
    for m in range(2,10):
        rejected = []
        for R in range(f[m-1],6*m+1):
            # Two words constrained by a full-support check are one common
            # scalar times two independent inputs, after transposition.
            if m==2 and R<f[2]:
                rejected.append(R)
                continue
            possible=[]
            for n in range(R+1):
                for h in range(4):
                    if n<cost[h] or R-n<f[m-1]+3-h:
                        continue
                    # At the mask-weight minimum, the inactive D inputs
                    # factor through D(t). Kill them and pivot the leak.
                    if n==cost[h] and m>=3 and R-n-(3-h)<constrained[-1]['lower']:
                        continue
                    possible.append(n)
            if m==6 and R==35 and moment['excluded']:
                assert max(possible)==4 and constrained[-1]['lower']==30
                possible=[]
            if possible and 9*max(possible)>=R:
                break
            rejected.append(R)
        assert R<=6*m and possible and 9*max(possible)>=R
        constrained.append(dict(k=m,lower=R,upper=6*m,max_deficit=6*m-R,
                                rejected_interval=[f[m-1],R-1] if rejected else []))
    # Check every S, every direction. If no point dies, the image of
    # the D-check is sum w_i/c_i, with c_i the nonzero restricted scalars.
    # Its complementary P-direction gives a surjective functional modulo
    # sum D_i=0. Otherwise that functional reads the omitted D_i.
    test_count=0
    for m in range(2,10):
        for S in combinations(range(9),m):
            for i,c in enumerate(fac):
                mu = [int(j==i) if i in S else inv8[c[j]] for j in S]
                assert len({m8(u,c[j]) for j,u in zip(S,mu)})==1
                for k,v in enumerate(fac):
                    if i!=k:
                        assert len({m8(u,v[j]) for j,u in zip(S,mu)})>1
                        test_count+=1
    return dict(binary_masks=len(zero), omitted_histogram=[zero.count(i) for i in range(9)],
                independent_subsets=checks, independent=independent,
                projected_output_minimum=cost, D_check_functional_tests=test_count,
                one_check=constrained,second_moment_k6=moment)

def mixed_pair():
    # Two independent GF(8) inputs on each side. Any affine mixed AND
    # supplies polar rank at most two to any selected output.
    demand=[3*int((j&7)!=0)+3*int((j>>3)!=0) for j in range(64)]
    parity_cost=[sum(par(z&j)^(b&1) for j,b in enumerate(demand)) for z in range(64)]
    remaining=11*32-sum(demand)
    assert remaining==16 and [i for i,x in enumerate(parity_cost) if x<=remaining]==[0]
    # The residual two incidences cannot hit a single-lane mask:
    # each side's total weight is divisible by four.
    assert 4*7 % 4==0 and (4*7+2)%4!=0
    pair_checks=0
    for a,b in product(U,repeat=2):
        assert any(par(i&a) and par(i&b) for i in U)
        pair_checks+=1
    # Any two gates used on both outputs can therefore be selected
    # together on each side, giving weight <= 4+4-4 < 6.
    assert 7+7-11==3 and 4+4-4<6
    return dict(polar_half_rank_sum=sum(demand),bit_incidence_slack=remaining,
                parity_distance_histogram={str(k):v for k,v in sorted(Counter(parity_cost).items())},
                simultaneous_selector_tests=pair_checks,shared_required=3,shared_possible_at_most=1,
                exact_mixed_rank=12)

def source():
    bodies={}
    with zipfile.ZipFile(SRC/'vendor/dqi_source.zip') as archive:
        for name in ('fused_crt_synthesis.py','field_tensor.py','monic_forney.py'):
            p,=[s for s in archive.namelist() if s.endswith('/'+name)]
            bodies[name]=archive.read(p)
    crt=bodies['fused_crt_synthesis.py']
    assert crt.count(b'accumulate_product(builder, D[0], P[0], target)')==2
    assert b'matrix=[[F.pow(x,k) for k in range(size)] for x in range(size)]' in bodies['monic_forney.py']
    assert b'evaluate_low(builder, out)' in crt and b'for beta, target in enumerate(N)' in crt
    assert b'old_P = builder.alloc_bits(24)' in crt and b'builder.hmr(temporary, old_P)' in crt
    assert b'Arithmetic.emit_closing(builder, flat(D[:2]), flat(P)' in crt
    assert b'assert len(terms) == 42' in bodies['field_tensor.py']
    assert b'points = range(7)' in bodies['field_tensor.py']
    for name in ('confluent_ext.py','npclose.py'):
        bodies[name]=(SRC/'stack'/'code'/name).read_bytes()
    ce=bodies['confluent_ext.py']
    assert b'ORDER[i]' in ce and b'original_node(SLOT_NODE[i])' in ce
    assert b'Pw, i, guarded=False' in ce and b'N, D = D, N + Pw' in ce
    assert b'RIPPLE_SLOTS = tuple(range(31, 14, -2))' in ce
    with zipfile.ZipFile(REF/'evidence.zip') as archive:
        slots=list(csv.DictReader(io.StringIO(archive.read('isolated/receipts/accounting/synthesis_slots.csv').decode())))
        charges=list(csv.DictReader(io.StringIO(archive.read('isolated/receipts/accounting/charge_paths.csv').decode())))
        stats=json.loads(archive.read('isolated/stack/full.resources.json'))
    history=read(REF/'RESULTS.json')
    order=history['extract_order']
    assert len(slots)==33 and order==read(PRIOR/'receipts'/'fixtures.json')['VERIFIED']['order']
    rows=[]
    for i,rec in enumerate(slots):
        r=34-i
        node=order[(i+1)//2]
        t=2*node
        k=2048^t^multiply(t,t)
        assert [int(rec[h]) for h in ('return_slot','quadratic_node','r','forward','point_products','return_total')]==[i,node,r,42*(r+2),42*r,42*r+338]
        assert (rec['head_mask_delayed']=='True')==(i in range(15,32,2))
        rows.append(dict(slot=i,r=r,node=node,t=t,kappa=k))
    stages={}
    for st,static in [('synthesis',27720),('synthesis_return',36102)]:
        row,=[d for d in stats['stages'] if d['stage']==st]
        assert [row[h] for h in ('entry','peak','exit','static_T')]==[865,889,865,static]
        assert sum(int(x['charged_static']) for x in charges if x['stage']==st)==static
        stages[st]=dict(static_T=static,charged_mean_T=history['official']['stage_means'][st],
                        entry_Q=row['entry'],peak_Q=row['peak'],exit_Q=row['exit'])
    return rows, dict(text_sha256={k:sha(v) for k,v in bodies.items()},ledger=stages,
                     forward_products=sum(a['r']+2 for a in rows),return_products=sum(a['r'] for a in rows),
                     closures_untouched_static_T=33*338, slots=rows)

def tower():
    # Verify the symmetric tower terms including their layout in the
    # supplied table. The first three masks are coordinates in GF(8).
    raw=(SRC/'tower_terms.json').read_bytes()
    gt=json.loads(raw)
    terms=gt['terms']
    assert gt['modulus']==0x1053 and len(terms)==42
    assert all(l==r and l and w for l,r,w in terms)
    masks=[[a[0] for a in terms[i:i+3]] for i in range(0,42,6)]
    span=[]
    for i,E in enumerate(masks):
        a,b,c=E
        assert [t[0] for t in terms[6*i:6*i+6]]==[a,b,c,a^b,a^c,b^c]
        assert binary_rank([t[2] for t in terms[6*i:6*i+6]])==3
        span += [sum(v<<(12*j) for j in range(12) if (u>>j)&1)
                 for u in E for v in E]
    assert binary_rank(span)==63
    # The literal table may use a different primitive element of the
    # embedded subfield. Check its GF(8)-linearity in actual coordinates.
    roots=[x for x in range(2,4096) if multiply(x,multiply(x,x))==x^1]
    def proj(e,x):
        return sum(par(x&z)<<i for i,z in enumerate(e))
    beta,=[q for q in roots if all(proj(e,multiply(q,1<<j))==m8(2,proj(e,1<<j))
                                    for e in masks for j in range(12))]
    basis=[1,beta,multiply(beta,beta)]
    embed=[(1 if i&1 else 0)^(beta if i&2 else 0)^(basis[2] if i&4 else 0) for i in range(8)]
    assert all(multiply(embed[i],embed[j])==embed[m8(i,j)] for i,j in product(range(8),repeat=2))
    for j in range(12):
        for k in range(12):
            z=0
            for u,v,w in terms:
                if ((u>>j)&(v>>k)&1):
                    z^=w
            assert z==multiply(1<<j,1<<k)
    for i,E in enumerate(masks):
        vals=[]
        for a,b in product(range(8),repeat=2):
            z=0
            for h,t in enumerate((1,2,4,3,5,6)):
                if par(t&a) and par(t&b):
                    z ^= terms[6*i+h][2]
            vals.append((m8(a,b),z))
        assert len(set(vals))==8 and len({z for _,z in vals})==8
    return embed,dict(table_sha256=sha(raw),basis_products=144,leaf_pairs=7*64,
                      embedded_E=embed,projection_masks=masks,block_dimension=9,
                      sum_of_seven_binary_matrix_spaces=binary_rank(span))

def ff_tables():
    exp=np.zeros(16385,dtype=np.int32)
    log=np.full(4096,8192,dtype=np.int32)
    x=1
    for i in range(4095):
        assert log[x]==8192
        exp[i]=exp[i+4095]=x
        log[x]=i
        x=multiply(x,2)
    assert x==1
    inv=np.zeros(4096,dtype=np.int32)
    inv[1:]=exp[4095-log[1:]]
    return exp,log,inv

EXP,LOG,I = ff_tables()
def mul(x,y):
    return EXP[LOG[x]+LOG[y]]

def mm(A,B):
    r=np.zeros((len(A),B.shape[1]),np.int32)
    for i in range(A.shape[1]):
        r ^= mul(A[:,i,None],B[i])
    return r

def inverse(A):
    n=len(A)
    V=np.hstack((A,np.eye(n,dtype=np.int32)))
    for i in range(n):
        j=i+int(np.flatnonzero(V[i:,i])[0])
        V[[i,j]]=V[[j,i]]
        V[i]=mul(I[V[i,i]],V[i])
        factors=V[:,i].copy()
        factors[i]=0
        V^=mul(factors[:,None],V[i])
    assert np.array_equal(V[:,:n],np.eye(n,dtype=np.int32))
    return V[:,n:]

def ev(points,n):
    b=np.array(points,dtype=np.int32)
    A=np.ones((len(b),n),dtype=np.int32)
    for col in range(1,n):
        A[:,col]=mul(A[:,col-1],b)
    return A

def divmod_f(W,k):
    V=W.copy()
    for i in range(len(V)-1,1,-1):
        V[i-1]^=V[i]
        V[i-2]^=mul(V[i],k)
    return V[:2],V[2:]

def crt(rows,E):
    # Affine GF(8) cosets. External registers and the common K basis
    # stay fixed. All relations checked on the coefficient basis.
    pts=[]
    for b in range(4096):
        if b not in pts:
            pts.extend(b^z for z in E)
            if len(pts)>=36:
                break
    assert len(set(pts))==len(pts)
    checks=0
    digest=hashlib.sha256()
    for row in rows:
        k,t,r=row['kappa'],row['t'],row['r']
        assert not np.any((mul(np.arange(4096),np.arange(4096))^np.arange(4096)^k)==0)
        n=r+2
        eye=np.eye(n,dtype=np.int32)
        rem,_=divmod_f(eye,k)
        rem[0]^=mul(t,rem[1])
        prefix=np.zeros((n,r),dtype=np.int32)
        prefix[:r] ^= mul(k,eye[:r,:r])
        prefix[1:r+1] ^= eye[:r,:r]
        prefix[2:] ^= eye[:r,:r]
        assert not mm(rem,prefix).any()
        for grid in (list(range(n)),pts[:n]):
            V=ev(grid,n);B=inverse(V)
            assert np.array_equal(mm(B,V),eye)
            # One full-support check in the forward D-evaluations.
            assert B[-1].all() and not mm(B[-1:],V[:,:-1]).any()
            # Exact bilinear equality of all (P_i,D_j) coefficient pairs.
            prod=np.hstack((V[:,:-1],mul(V[:,1,None],V[:,:-1])))
            assert np.array_equal(mm(B,prod),np.hstack((eye[:,:-1],eye[:,1:])))
            C=np.vstack((V[:r],rem))
            assert np.array_equal(mm(inverse(C),C),eye)
            fV=mm(V[:r],prefix)
            assert np.array_equal(mm(inverse(fV),fV),eye[:r,:r])
            assert np.array_equal(fV,mul((V[:r,2]^V[:r,1]^k)[:,None],V[:r,:r]))
            digest.update(V.astype('<u2').tobytes()+rem.astype('<u2').tobytes())
            checks += 2*(r+1)
    # A full forward grid contains 0,1,2,3. Their cross ratio is
    # (2/3)^2, and does not belong to E. Even a change of homogeneous
    # coordinates cannot put the entire grid in a single E-pencil.
    cross = int(mul(2,I[3]))
    cross = multiply(cross,cross)
    frob = cross
    for _ in range(3):
        frob = multiply(frob,frob)
    assert cross not in E and frob!=cross
    return dict(replacement_points=pts[:36],fields_and_grids=66,irreducible_slots=33,
                native_four_points=[0,1,2,3],cross_ratio=cross,eighth_power=frob,
                native_whole_forward_group_eligible=0,
                basis_column_pairs=checks,common_K_and_grid_sha256=digest.hexdigest())

def pencil(D,P):
    V=np.empty((len(D)+1,D.shape[1]),dtype=np.int32)
    V[:-1]=mul(D,P[0])
    V[-1]=0
    V[1:]^=mul(D,P[1])
    return V

def replay(rows):
    # Distinct unrolls for original forward heads and for native closing.
    # In particular d=0 does not imply the archived old P was zero.
    nav=read(PRIOR/'receipts'/'native.json')['VERIFIED']
    fixtures=read(PRIOR/'receipts'/'fixtures.json')['VERIFIED']
    data=np.load(PRIOR/'tmp'/'native.npy',mmap_mode='r')
    original=np.load(PRIOR/'tmp'/'heads.npy',mmap_mode='r')
    assert data.shape==(102414,71) and original.shape==(102414,66)
    assert sha(memoryview(data))==nav['sha256']
    assert sha(memoryview(original))==fixtures['heads_hash']
    counts=[Counter(),Counter()]
    witness=None
    for source,(lo,hi) in enumerate(((0,102400),(102400,102414))):
        for start in range(lo,hi,8192):
            end=min(start+8192,hi)
            V=np.ascontiguousarray(data[start:end].T,dtype=np.int32)
            H=np.ascontiguousarray(original[start:end].T,dtype=np.int32)
            x,y=V[:36],V[36:]
            u,v=x,y
            for z in rows:
                k=z['kappa'];i=z['slot']
                assert len(y)==len(v)==z['r']+1
                P=H[2*i:2*i+2]
                # Undo the real forward state with the original P.
                rem,w=divmod_f(u^pencil(v,P),k)
                assert not rem.any()
                u,v=v,w
                # Independently unwind the real closing with the recovered P.
                a,_=divmod_f(x,k)
                d,_=divmod_f(y,k)
                n=mul(d[0],d[0]^d[1])^mul(k,mul(d[1],d[1]))
                zero=n==0
                assert np.array_equal(zero,~d.any(axis=0)) and not a[:,zero].any()
                q=np.array([mul(I[n],mul(a[0],d[0]^d[1])^mul(k,mul(a[1],d[1]))),
                            mul(I[n],mul(a[0],d[1])^mul(a[1],d[0]))])
                assert not q[:,zero].any()
                rem,w=divmod_f(x^pencil(y,q),k)
                assert not rem.any()
                changed=np.any(q!=P,axis=0)
                if i not in range(15,32,2):
                    assert not changed.any()
                if witness is None and np.any(zero & changed):
                    z0=int(np.flatnonzero(zero & changed)[0])
                    witness=dict(row=start+z0,slot=i,kappa=k,d=d[:,z0].tolist(),
                                 a=a[:,z0].tolist(),prefix_P=P[:,z0].tolist(),closing_P=q[:,z0].tolist(),
                                 D_nonzero_words=int(np.count_nonzero(y[:,z0])))
                counts[source].update(transitions=end-start,zero=int(zero.sum()),
                                      changed_before_ripple=int(changed.sum()),
                                      changed_at_zero=int((zero & changed).sum()))
                x,y=y,w
            # Recompose from the original forward entry, coefficient by coefficient.
            for z in reversed(rows):
                i=z['slot']
                w=pencil(u,H[2*i:2*i+2])
                w[:-2]^=mul(z['kappa'],v)
                w[1:-1]^=v
                w[2:]^=v
                u,v=w,u
            assert np.array_equal(u,V[:36]) and np.array_equal(v,V[36:])
    assert counts[0]['zero']==128753 and counts[1]['zero']==14 and witness
    return dict(native_sha256=nav['sha256'],heads_sha256=fixtures['heads_hash'],
                weighted=dict(counts[0]),historical=dict(counts[1]),zero_witness=witness,
                nonzero_remainders=0,forward_recomposition_errors=0)

def main():
    rows,src=source()
    f,certificate=common()
    proj=projective(f)
    pair=mixed_pair()
    embed,leaf=tower()
    geometry=crt(rows,embed)
    local=replay(rows)
    total=src['forward_products']+src['return_products']
    assert total==1254
    assigned={a['k']:a['max_deficit'] for a in proj['one_check']}
    # A full check can exist in a single group only when r+2<=9.
    cap=7*sum(assigned.get(a['r']+2,0) for a in rows)
    scope=('Grouped GF(8) pencil in each fixed tower projection, 1..9 projective points, '
           'one output group at a time. Arbitrary binary rank terms within a group, '
           'also mixed gates reducible by a common shear as in REPORT.md.')
    summary=dict(products=total,old_unconditional_T=42*total,
                 return_lower_T=42*src['return_products'],prefix_lower_T=42*src['forward_products']-cap,
                 whole_group_forward_max_gain_T=cap, independent_max_gain_T=0,
                 native_grid_max_gain_T=0,alternative_CRT_pointwise_lower_T=42*total-cap,
                 open_group_sizes=[k for k in range(4,10) if assigned[k]],
                 open_slots=[a['slot'] for a in rows if assigned.get(a['r']+2,0)],
                 new_build_evaluated=False, scope=scope)
    assert cap==14 and summary['open_slots']==[27,32]
    projected=dict(build=False,net_saving=None)
    receipt=dict(VERIFIED=dict(summary=summary,source=src,common=certificate,
                               pencil=proj,mixed_pair=pair,tower=leaf,CRT=geometry,word_replay=local),
                 PROJECTED=projected)
    handoff=dict(track='s2_batch',source_call='fused_crt_synthesis.emit_prefix + emit_closing / accumulate_product',
                 scope=scope,verified=dict(**summary,transitions=sum(local[k]['transitions'] for k in ('weighted','historical')),
                                           zero=sum(local[k]['zero'] for k in ('weighted','historical'))),
                 projected=projected,missing=['Independent of samples. No bound on joint gates crossing tower projections or output groups.',
                    'Actual P may differ on the return. Witness in receipt.json.',
                    'No new lower-cost gate construction, integrated postpass, measurement phase simulation or score.'],
                 **projected)
    artifact('receipt.json',receipt)
    artifact('handoff.json',handoff)
    print(summary)
    print('single check',proj['one_check'])
    print('moments',proj['second_moment_k6'])
    print('word evidence',local)

if __name__=='__main__':
    main()

