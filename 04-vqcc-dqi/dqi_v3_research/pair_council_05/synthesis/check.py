# SPDX-License-Identifier: Apache-2.0
"""First synthesis: receipt join, prefix-state obstruction and W2 transfer.
Only small deterministic checks. No external binaries, no heavy cohort reruns.
"""
from pathlib import Path
from collections import Counter, deque
from functools import lru_cache
import hashlib, json, math, time
import numpy as np
import psutil

HERE=Path(__file__).resolve().parent
R5=HERE.parent
R4=R5.parent/'pair_council_04'
HI=tuple(range(9,36,2))
CAP=290e9/1.1912604648115832/876**2
hashes={}

def sha(x):
    return hashlib.sha256(x).hexdigest()

def read(path,verified=True):
    blob=path.read_bytes()
    hashes[str(path.relative_to(R5.parent)).replace('\\','/')]=sha(blob)
    v=json.loads(blob.decode('utf-8-sig'))
    return v['VERIFIED'] if verified else v

def sum_t(ops):
    return sum(ops.get(k,0) for k in ('CCX','CCZ','CSWAP'))

def bitrank(rows):
    a={}
    for x in rows:
        while x:
            t=x.bit_length()
            if t not in a:
                a[t]=x
                break
            x^=a[t]
    return len(a)

def gf(a,b,n,mod):
    v=0
    while b:
        if b&1:v^=a
        a<<=1
        if a>>n:a^=mod
        b>>=1
    return v

def f(a,b):
    return gf(a,b,12,0x1053)

def pwr(a,n,mul=f):
    q=1
    while n:
        if n&1:q=mul(q,a)
        n>>=1
        a=mul(a,a)
    return q

def receipts():
    old=read(R4/'receipts/q2chain.json')
    chair=read(R5/'RESULTS.json')
    layouts=chair['layouts']
    log=lambda n: read(R5/'receipts'/(n+'.json'))
    n=log('numerator_chain')
    c=log('compatible_chain')
    sx=log('suffix')
    qt=log('quintic')
    j=log('join')
    a=read(R5/'astra_selector/receipt.json')
    g=read(R5/'gemini_geometry/receipt.json')
    h=read(R5/'gemini_hankel/receipt.json')
    sp=read(R5/'gemini_spectral/receipt.json')
    l=read(R5/'astra_link/receipt.json')
    fu=read(R5/'gemini_fusion/receipt.json',False)
    neo=read(R4/'neon_quintic/receipt.json')
    glob=read(R4/'neon_global/receipt.json')
    part=read(R4/'neon_partition/receipt.json')
    ref=old['pair_sha256']
    assert all(t==ref for t in (g['cohort_sha256'],h['cohort_pair_sha256'],sp['shared_pair_sha256'],
         n['pair_sha256'],c['pair_sha256'],j['cohort'],qt['cohort_sha256'],sx['cohort'],
         a['pair_sha256_102440'],chair['cohort_pair_sha256']))
    assert old['cuts']==n['cuts']==c['cuts']
    assert [row['r'] for row in n['levels']]==list(range(35,2,-2))+list(range(3,36,2))
    t={}
    for mode in ('sp','ab'):
        for data in (old,n,c):
            for row in data['levels']:
                assert sum_t(row[mode]['ops'])==row[mode]['T'] and row[mode]['Q']<=876
                i=35-row['r']
                assert row['live']==(840 if i<6 else 855-3*i)
        assert all(x[mode]==y[mode] for x,y in zip(n['levels'],c['levels'],strict=True))
        fn=sum(z[mode]['T'] for z in n['levels'][:17])+861
        rn=sum(z[mode]['T'] for z in n['levels'][17:])+861
        r4=sum(z[mode]['T'] for z in old['levels'])+20937
        direct=fn+rn+19215
        comp=direct+2*6174
        assert r4==old['layouts'][mode]['known_T']==layouts['anchor'][mode]['known_T']
        assert direct==layouts['numerator'][mode]['known_T']==n['layouts'][mode]['known_T']
        assert comp==layouts['compatible'][mode]['known_T']==c['layouts'][mode]['known_T']
        assert c['bridge_forward']['T']==c['bridge_reverse']['T']==6174
        t[mode]=dict(N_fwd_pack=fn,N_inv_pack=rn,N=direct,LD=comp,r4=r4,saved=r4-comp)
    for name in ('same','independent'):
        assert layouts['numerator'][name]['known_T']==20937+sum(
            (min(row[x]['T'] for x in ('sp','ab')) if name=='independent'
             else row['ab' if 9<=row['r']<=25 else 'sp']['T']) for row in n['levels'])
    old5=sum(x['ab']['T'] for x in n['levels'] if x['r']==5)
    q=qt['layouts']['one']
    for side in ('forward','inverse'):
        assert q[side]==qt['layouts']['AB'][side]
        assert q[side]['F5_trace']==neo[side]['ledger_sha256']
        assert q[side]['T']==sum_t(q[side]['ops'])==neo[side]['T']+q[side]['arithmetic_T']
    inc=q['total_T']-old5
    assert old5==2641 and inc==19792 and neo['total_T_F5_and_inv']==19918
    base=t['ab']['N']+inc
    assert base==186410
    all_A=0
    for row in j['all_joined_cuts']:
        k=str(row['r'])
        v=a['levels'][k]
        assert v['D_sha256_102440']==row['locator_sha256']==n['cuts'][k][0]
        assert v['target_sha256']==row['xor_sha256_all']
        assert v['T']==row['Astra_T']
        m=v['m']
        expected=(4095+int(k))*v['line_T']+8190+int(k)
        assert v['T']==(2*expected+42 if int(k)<9 else expected)
        all_A+=v['T']
    assert all_A==a['forward_T']==a['inverse_T']==1349664
    before=base+2*(all_A-a['levels']['5']['T'])
    assert before==j['known_T_with_all_selectors_before_H']==2656074
    ta=l['H']['joint_per_direction']['T']
    assert before+2*ta==9086954 and j['H_word_errors']==0
    assert j['single_process_test']['errors']==j['single_process_test']['unpaid_HMR']==0
    assert sx['weighted']==102400 and sx['errors']==sx['unpaid_HMR']==0
    assert sorted(x['r'] for x in sx['rows'])==list(HI)
    for x in sx['rows']:
        assert x['T_each']==sum_t(x['opcodes']) and x['Q']<=876
        assert x['locator_hash']==n['cuts'][str(x['r'])][0]
    suffix=2*sum(x['T_each'] for x in sx['rows'])
    shifts=2*sum(3*9*6*(r-1) for r in HI)
    direct=2*sum((4096-r)//8+(4097-r)//8-26 for r in HI)
    assert suffix==sx['T_both']==109696 and direct==27768
    assert fu['suite1_repricing']['design_exact_on_R4_SP_domain_projected_T' if 'design_exact_on_R4_SP_domain_projected_T' in fu['suite1_repricing'] else 'R4_neon_fusion_on_R4_SP_domain_projected_T']==165662+1636+32928
    assert h['suite1_tellegen_gate']['forward']['T']==h['suite1_tellegen_gate']['inverse']['T']==6174
    assert sp['suite2_odd_parity_selector']['odd_k_group16_order_violations']==468
    assert g['suite6_gate_selector']['window16_V4_reversible_selector']['T_forward']==856
    assert not any(n['layouts'][u]['unpaid_HMR'] for u in ('sp','ab'))
    return dict(cohort=ref,arithmetic=t,F5_old=old5,F5_net=inc,base_N_AB_with_F5=base,
                selectors_per_direction_excl_F5=all_A-a['levels']['5']['T'],
                with_selectors_before_H=before,with_H_projected=before+2*ta,
                suffix=suffix,suffix_shifts=shifts,suffix_visits_and_seed=suffix-shifts,
                base_plus_suffix=base+suffix,remaining_exclusive=CAP-base-suffix,
                chair_prefix_bound=direct,chair_prefix_subtotal=base+suffix+direct,
                actual_3bit_prefixes_differ_at_35=next(v['prefix_mismatch_count'] for v in sx['rows'] if v['r']==35))

def direct_ab():
    old=read(R5/'receipts/block_bound.json')
    out={}
    for width in range(1,10):
        p=[0]
        for j in range(1,4096):
            p.append(min(p[i-1]+bitrank(range(i,j+1)) for i in range(max(1,j-width+1),j+1)))
        k=2*sum(p[4096-r]+p[4097-r]-26 for r in HI)
        v=old['consecutive'][str(width)]
        assert v['both']==k and v['profile_sha256']==sha(np.array(p,dtype='<u2').tobytes())
        out[str(width)]=k
    assert out['6']==151376 and out['7']==141818
    return out

# A separate 9-bit field for the public binary indices of the windows.
# It is not a subfield of GF(4096).
def g8(a,b):
    return gf(a,b,3,11)

def coeff(x):
    return (x&7,(x>>3)&7,x>>6)

def m9(x,y):
    # K=GF(8)[t]/(t^3+t+2), base 1,t,t^2, low coefficient first.
    a,b,c=coeff(x)
    u,v,w=coeff(y)
    d=g8(b,w)^g8(c,v)
    e=g8(c,w)
    return (g8(a,u)^g8(2,d)) | ((g8(a,v)^g8(b,u)^d^g8(2,e))<<3) | ((g8(a,w)^g8(b,v)^g8(c,u)^e)<<6)

def norm(x):
    a,b,c=coeff(x)
    q=lambda u:g8(u,u)
    cube=lambda u:g8(q(u),u)
    return cube(a)^g8(2,cube(b))^g8(4,cube(c))^g8(a,q(c))^g8(a,q(b))^g8(2,g8(b,q(c)))^g8(2,g8(g8(a,b),c))

def build_table():
    assert not any((g8(g8(x,x),x)^x^2)==0 for x in range(8))
    # Bilinearity of m9 is transparent. Expand columns for vectorized CPU reference only.
    T=np.zeros((512,512),dtype=np.uint16)
    for i in range(9):
        col=np.array([m9(1<<i,x) for x in range(512)],np.uint16)
        T[1<<i:2<<i]=T[:1<<i]^col
    assert np.array_equal(T,T.T)
    for v in range(512):
        assert norm(v)==pwr(v,73,m9)
        assert not v or pwr(v,511,m9)==1
        h=m9(pwr(v,72,m9),pwr(norm(v),6,g8))
        assert h==pwr(v,510,m9) and m9(v,h)==int(v!=0)
    return T

def row_ops(cols):
    A=[sum(((cols[j]>>i)&1)<<j for j in range(9)) for i in range(9)]
    ops=[]
    def add(i,j):
        A[j]^=A[i]
        ops.append((i,j))
    for j in range(9):
        if not (A[j]>>j)&1:
            add(next(i for i in range(j+1,9) if (A[i]>>j)&1),j)
        for i in range(9):
            if i!=j and (A[i]>>j)&1:add(j,i)
    assert A==[1<<i for i in range(9)]
    return ops[::-1]

def test_decode(T):
    R=np.arange(512,dtype=np.uint16)
    def sq(x):return T[x,x]
    def half(x):
        y=x
        for _ in range(4):y=sq(sq(y))^x
        return y
    def tr(x):return half(x)^sq(half(x))^x
    def inv(x):return np.array([pwr(int(v),510,m9) for v in x],np.uint16)
    hh=half(R)
    hi=np.argsort(hh).astype(np.uint16)
    assert np.array_equal(hh[hi],R) and np.all(tr(R)<=1) and tr(1)==1
    rt=np.array([pwr(v,256,m9) for v in range(512)],np.uint16)
    fix=rt[hi]
    ops=row_ops([int(fix[1<<j]) for j in range(9)])
    v=R.copy()
    for a,b in ops:
        v^=((v>>a)&1)<<b
    assert np.array_equal(v,fix)
    a,b=(z.astype(np.uint16) for z in np.triu_indices(512))
    s=a^b
    p=T[a,b]
    assert len(set((s.astype(np.uint32)*512+p).tolist()))==len(s)==131328
    h=inv(R)[s]
    def divide(d,u,x,j):
        # d=0 is the identity branch; validate the correction on the old register.
        y=T[sq(u^(d==0)) if j else u^(d==0),x]
        flag=T[d,u^(d==0)]&1
        assert np.array_equal(x,T[sq(d) if j else d,y]^y^(y*flag))
        return y
    v=divide(s,h,p,1)
    u=np.where(s,half(v),rt[v])
    a0=divide(h,s,u,0)
    mx=np.array([1<<(v.bit_length()-1) if v else 0 for v in range(512)],np.uint16)
    f=((mx[s]&a0)!=0)
    aa=a0^(s*f)
    assert np.array_equal(aa,a) and np.array_equal(aa^s,b)
    assert np.array_equal(f,tr(T[h,aa]))
    # Reverse on the actual sorted pair.
    u2=divide(s,h,aa^(s*tr(T[h,aa])),0)
    v2=np.where(s,hi[u2],sq(u2))
    assert np.array_equal(divide(h,s,v2,1),p)
    return dict(pairs=len(s),double_prefixes=int(np.sum(s==0)),upper_T_each=75+60+110+8+len(ops)+26,
                controlled_correction_CX=len(ops),extra_bits=18,errors=0,
                all_512_norm_and_inverse_tests=True)


def aggregate(T):
    # Every 9-bit ordered pair, using the two telescoping runs.
    A,B=(z.astype(np.uint16) for z in np.triu_indices(512))
    def add(s,p,t,q):
        return s^t,p^q^T[s,t]
    # high-only window contributions [B]-[A] plus 2[A]
    s,p=add(B,0,A,T[A,A])
    s,p=add(s,p,np.zeros_like(A),T[A,A])
    assert np.array_equal(s,A^B) and np.array_equal(p,T[A,B])
    # Full scans for diverse prefix histograms. Inputs to the transfer are bin populations.
    rng=np.random.default_rng(5152026)
    count=0
    transitions=0
    repeated=0
    for r in HI:
        m=(r-2).bit_length()
        z=(1<<m)-(r-1)
        rows=[]
        for k in range(r+1):
            for labels in (list(range(1,1+k)),list(range(4096-k,4096)),
                           sorted((rng.choice(4095,size=k,replace=False)+1).tolist()),
                           list(range(7,7+k)),[8*i+7 for i in range(k)]):
                rows.append([0]*(r-k)+labels)
        x=np.array(rows,np.uint16)
        pref=x>>3
        hist=np.zeros((len(x),512),np.uint16)
        for i,col in enumerate(pref.T):
            hist[np.arange(len(x)),col]+=x[:,i]!=0
        c=np.full(len(x),z,np.uint16)
        s=np.zeros(len(x),np.uint16)
        p=s.copy()
        for rev in (False,True):
            for t in (range(1,512) if rev else range(511,0,-1)):
                if not rev:c+=hist[:,t]
                v=t^(t-1)
                top=(c>>m)&1
                e=top&(1^(c&1))
                two=top^e
                assert np.array_equal(e,c==z+r-1) and np.array_equal(two,c==z+r)
                if rev:s^=v*e
                p^=(T[v,s^(t-1)]*e)^(T[v,v]*two)
                if not rev:s^=v*e
                else:c-=hist[:,t]
            if not rev:
                a,b=pref[:,:2].T
                assert np.array_equal(s,a^b) and np.array_equal(p,T[a,b])
                assert np.array_equal(c+hist[:,0],z+np.count_nonzero(x,axis=1))
                repeated+=int(np.sum((a==b)&(a!=0)))
            else:assert not s.any() and not p.any() and np.all(c==z)
        count+=len(rows)
        transitions+=len(rows)*2*511
    return dict(exhaustive_pairs=len(A),directed_rows=count,nonzero_equal_prefix_rows=repeated,
                window_transitions=transitions,errors=0)

@lru_cache(None)
def line(n,k):
    if n==k:return n
    q=deque([(0,0)])
    seen={0}
    while q:
        s,d=q.popleft()
        if s>>(n-1):return d
        moves=((s<<1)|1)
        if s.bit_count()==k:moves&=s
        while moves:
            t=moves&-moves
            moves^=t
            a=s^t
            if a not in seen:
                q.append((a,d+1))
                seen.add(a)
    raise AssertionError((n,k))

def baseline(dec):
    costs={}
    for r in HI:
        m=(r-2).bit_length()
        live=840 if r>=31 else 855-3*(35-r)
        k=min(10+m,876-live-18-m-1)
        q=line(10+m,k)
        scan=(4095+r)*(q+1) # no per-label tag: omit A, keep top carry
        costs[str(r)]=dict(pebbles=k,path=q,scan=scan,transfer_T=511*10,
                           prefix_upper_each=scan+511*10+dec['upper_T_each'])
    return dict(by_r=costs,both_prefix_upper=2*sum(x['prefix_upper_each'] for x in costs.values()))

def basis(rows):
    a={}
    for x in rows:
        while x:
            t=x.bit_length()
            if t not in a:
                a[t]=x
                break
            x^=a[t]
    return tuple(a.values())

def weight_tables(T,r,maxw):
    # Difference row spaces. H+1..Bmax may all be the smallest earlier prefix.
    m=(r-2).bit_length()
    start=(1<<m)-(r-1)
    assert bitrank([(start+j)^(start+j+1) for j in range(r-2)])==m
    Bmax=(4097-r)//8
    bset=()
    generic=[[0]*min(h,maxw) for h in range(512)]
    special=[[0]*min(h,maxw) for h in range(512)]
    for h in range(511,0,-1):
        if h+1<Bmax:bset=basis((*bset,(h+1)^(h+2)))
        assert len(bset)<=9
        # The vectors v_y=y xor (l-1) span the adjacent differences of the interval.
        vy=()
        prod=()
        for length in range(1,len(generic[h])+1):
            l=h-length+1
            if l<16:break
            generic[h][length-1]=min(8*length,r).bit_length()
            if h>=Bmax:continue
            u=l^(l-1)
            vy2=basis((*vy,u))
            if len(vy2)>len(vy):
                prod=basis((*prod,*(int(T[u,x]) for x in bset)))
            vy=vy2
            special[h][length-1]=m+1+len(vy)+len(prod)
            # Spot-check against literal differences for one earlier hit count per bit,
            # all permitted high prefixes B in the sampled intervals, and each possible y.
            if r in (9,35) and h in (47,233,436,490) and length in (1,3,7,10,12):
                rows=[(start+j)^(start+j+1) for j in range(r-2)]
                for t in range(l,h+1):
                    v=t^(l-1)
                    for b in (l-1,*range(h+1,Bmax+1)):
                        j=r-2 if b==l-1 else r-1
                        d=(start+j)^(start+j+1)
                        rows.append(d|(v<<8)|(int(T[v,b])<<17))
                assert bitrank(rows)>=special[h][length-1]
    return generic,special

def solve(weights,w):
    dp=[0]
    for row in weights[1:]:
        dp.append(min(dp[-i-1]+v for i,v in enumerate(row[:w])))
    return dp[-1]

def state_bound(T):
    wmax=16
    data={w:dict(general=0,witt=0) for w in range(1,wmax+1)}
    by_r={}
    for r in HI:
        generic,special=weight_tables(T,r,wmax)
        vals={}
        for w in data:
            u=solve(generic,w)
            v=solve(special,w)
            # Loss <=5 on entry. On inverse add at most 18 bits for supplied prefixes.
            for key,score in (('general',u),('witt',v)):
                data[w][key]+=2*score-5-23
            vals[w]=[u,v]
        by_r[str(r)]=vals
    for key in ('general','witt'):
        assert all(data[w][key]>=data[w+1][key] for w in range(1,wmax))
    remaining=CAP-186410-109696
    assert data[3]['general']>remaining>data[4]['general']
    return dict(bounds=data,per_r_before_loss=by_r,
              last_excluded={k:max(w for w,x in data.items() if x[k]>remaining) for k in ('general','witt')},
              loss_per_call=[5,23],comparison_budget=remaining)

def poly(xs):
    p=[1]
    for x in xs:
        p=[f(x,a)^b for a,b in zip(p+[0],[0]+p)]
    return p

def span_check():
    # Certify low-support affine span by explicit products and the Lagrange basis.
    assert bitrank([f(1<<i,1<<j) for i in range(7) for j in range(7)])==12
    roots=list(range(8,42))
    def four(K,u,v):
        used=set(range(8))|set(K)
        x=next(x for x in range(128) if x not in used and x^u not in used)
        used.update((x,x^u))
        y=next(y for y in range(128) if y not in used and y^v not in used)
        return x,x^u,y,y^v
    # r=35, 34 factors K. Test all 12 target scalar directions for each K.
    rows=[]
    for z in roots:
        K=[x for x in roots if x!=z]
        p=poly(K)
        for i in range(12):
            u,v=1<<min(6,i),1<<max(0,i-6)
            x,a,y,b=four(K,u,v)
            def vect(X,Y):
                t=[f(X,c)^d for c,d in zip(p+[0],[0]+p)]
                t=[f(Y,c)^d for c,d in zip(t+[0],[0]+t)]
                return sum(c<<(12*j) for j,c in enumerate(t[:-1]))
            w=vect(x,y)^vect(a,y)^vect(x,b)^vect(a,b)
            assert w==sum(f(c,1<<i)<<(12*j) for j,c in enumerate(p))
            rows.append(w)
    assert bitrank(rows)==408
    for i in range(7):
        x=next(y for y in range(42,128) if y^(1<<i)>=42)
        rows.append(sum((a^b)<<(12*j) for j,(a,b) in enumerate(zip(poly(roots+[x]),poly(roots+[x^(1<<i)])))))
    assert bitrank(rows)==415
    return dict(low_min=8,low_max=127,coefficient_directions_35=415,
                product_span=12,numerator_directions_35=420,loss=5)


def edge_audit():
    # The first three scalar updates of the fixed-wire Mirror chart at k=2.
    # Construct two tails with the SAME alpha_2=3.
    def mirror(x,y,u,v):
        c,d=u^v,f(u,y)^f(v,x)
        W=[c,d]+[0]*66+[f(x,y),x^y]
        hist=[]
        de=1
        for t in range(3):
            a=W[t]
            sw=de>0 and a!=0
            m=(69-t-abs(de))//2
            for i in range(1,(69-t)//2+1):
                l=t+i
                r=70-i
                if sw:
                    if i<=m:
                        w=f(pwr(a,4094),W[l])
                        W[l],W[r]=W[r]^w,w
                    else:W[l],W[r]=W[r],W[l]
                elif i<=m:W[l]^=f(a,W[r])
            nxt=1-de if sw else 1+de
            hist.append([de,a,sw,nxt])
            de=nxt
        return hist
    iv=pwr(3,4094)
    a=mirror(1,2,iv,iv)
    b=mirror(1,3,1,3)
    assert a[-1]==[-1,3,False,0] and b[-1]==[1,3,True,0]
    # The zero bin has 255 real choices and unlimited zero padding.
    def fiber(pad):
        dp=[1]+[0]*35
        for group in range(16):
            vals=[(sum(math.comb(255,i) for i in range(n+1)) if group==0 and pad
                   else math.comb(256,n)) for n in range(36)]
            dp=[max(dp[k-j]*vals[j] for j in range(k+1)) for k in range(36)]
        return dp[-1]
    a0,a1=fiber(False),fiber(True)
    assert a1>a0 and a1.bit_length()==a0.bit_length()==260
    # Geometric scope: an affine line transverse to the hyperoval plane meets it once.
    geo=read(R5/'gemini_geometry/receipt.json')
    O=set(geo['suite3_incidence_obstructions']['AG3_16_hyperoval_witness']['O18'])
    F16=[i for i in range(4096) if pwr(i,16)==i]
    assert len(F16)==16 and 2 not in F16
    direction=next(d for d in range(1,4096) if len(O&{4^f(d,t) for t in F16})==1)
    pts=sorted({4^f(direction,t) for t in F16})
    assert O&set(pts)=={4}
    # N_1=D' for g=1 fails on D=X(X+1), but N=X is correct.
    assert poly([0,1])==[0,1,1]
    # Ordinary polynomial parity on Z/64Z, sixth difference is nonzero.
    fun=[(48*x+20*x*x+60*x**3+23*x**4+52*x**5+54*x**6)%64 for x in range(64)]
    assert fun==[x&1 for x in range(64)]
    for _ in range(6):fun=[(v-u)%64 for u,v in zip(fun,fun[1:])]
    assert fun[0]==32
    # Nonzero anchor denominator plus shift by 70: I=(Y^2+4)^(-1) on Y^117=1.
    # Polynomial grid on F*: multiplication by degree-70 A^2 cannot send a
    # nonzero degree <=2046 to degree <=69. Build the first 70 tail rows.
    assert len({pwr(x,35) for x in range(1,4096)})==117
    assert not any(pwr(x,35) in (2,4) for x in range(1,4096))
    def anchor_rows():
        a=[0]*4095
        den=pwr(1^pwr(2,117),4094)
        for j in range(117):
            v=f(den,pwr(2,116-j))
            a[(70*j)%4095]=f(v,v)
        assert all((a[(i-70)%4095]^f(4,a[i]))==int(i==0) for i in range(4095))
        table=[[a[i-j] for j in range(70)] for i in range(2065,2135)]
        rank=0
        for j in range(70):
            k=next((k for k in range(rank,70) if table[k][j]),None)
            if k is None:continue
            table[rank],table[k]=table[k],table[rank]
            inv=pwr(table[rank][j],4094)
            for k in range(rank+1,70):
                c=f(table[k][j],inv)
                if c:table[k]=[x^f(y,c) for x,y in zip(table[k],table[rank])]
            rank+=1
        return rank
    assert anchor_rows()==70
    return dict(mirror_same_alpha=[a,b],Lagrange_weight=iv,
                log2_max_fiber_distinct=math.log2(a0),log2_max_fiber_padded=math.log2(a1),
                corrected_fiber_size=str(a1),bits_per_fiber=260,hyperoval_transverse_direction=direction,
                line=pts,intersection=[4],W6_delta6=32,A2_field_rank_mod_degree11=70)

def report():
    start=time.monotonic()
    led=receipts()
    print('ledger ok',led['remaining_exclusive'],flush=True)
    T=build_table()
    dec=test_decode(T)
    agg=aggregate(T)
    print('decoder and transfer',dec,agg,flush=True)
    bounds=state_bound(T)
    print('cutoffs',bounds['last_excluded'],flush=True)
    direct=direct_ab()
    aff=span_check()
    edge=edge_audit()
    base=baseline(dec)
    h=sha(Path(__file__).read_bytes())
    rec=dict(SPDX_License_Identifier='Apache-2.0',
        VERIFIED=dict(scope='Small independent algebra, rank, dynamic programs and reconciliation of existing receipts. No new weighted or gate-level run.',
                      receipt_join=led,direct_ab_both=direct,decoder_algebra=dec,transfer=agg,
                      state_rank=bounds,low_support=aff,corrections=edge),
        PROJECTED=dict(baseline=base,whole_T=None,whole_Q=None,score=None,build_allowed=False),
        CERTIFIED=None,check_sha256=h,inputs_sha256=hashes,
        peak_RSS_bytes=psutil.Process().memory_info().peak_wset,
        runtime_s=round(time.monotonic()-start,3))
    assert rec['peak_RSS_bytes']<400_000_000
    (HERE/'receipt.json').write_text(json.dumps(rec,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print('done',bounds['bounds'],edge,base['both_prefix_upper'],flush=True)

if __name__=='__main__':
    report()

