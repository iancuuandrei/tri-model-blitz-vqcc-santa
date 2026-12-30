# SPDX-License-Identifier: Apache-2.0
"""Rank of fixed linear projections of D(x)^(1+2^k) and an exact
kernel search over the public DQI field. No circuit is simulated here.
This is a restriction on one family of proposed scans only.
"""
import json,sys,hashlib
from pathlib import Path
from math import gcd
ROOT=Path(__file__).resolve().parents[1]
def mul(a,b):
    v=0
    while b:
        if b&1:v^=a
        a<<=1;b>>=1
        if a>=4096:a^=0x1053
    return v
def power(a,b):
    x=1
    while b:
        if b&1:x=mul(x,a)
        a=mul(a,a);b>>=1
    return x
def vectors(xs):
    a=[0]
    for b in xs:a.extend([x^b for x in a])
    return a
U=(1<<4096)-1
LO=[U//((1<<h)+1) for h in (1<<j for j in range(12))]
def translate(mask,x):
    # Bit j moves to j xor x.
    while x:
        h=x&-x;x-=h;m=LO[h.bit_length()-1]
        mask=((mask&m)<<h)|((mask>>h)&m)
    return mask
def find(e,representatives,target,full):
    hyp={power(x,e) for x in range(1,4096)}
    assert len(hyp)==4095//gcd(e,4095)
    nodes=[0]*7;ans={};pivots=[]
    for a in representatives:
        assert a not in hyp
        yes=sum(1<<j for j in range(1,4096) if mul(a,j) not in hyp)
        def dfs(B,valid,eligible):
            depth=len(B);nodes[depth]+=1
            if depth not in ans:
                ans[depth]=[mul(a,x) for x in B]
                vals=vectors(ans[depth]);assert len(set(vals))==2**depth and not hyp.intersection(vals)
            if depth>=target:return not full
            # A canonical echelon basis in increasing pivot order.
            # Bits at earlier pivot positions have already been cleared.
            cand=valid&eligible
            while cand:
                l=cand&-cand;cand-=l
                v=l.bit_length()-1;j=v.bit_length()-1
                nex=valid&translate(valid,v)
                hi=eligible&LO[j]&(U^((1<<(2<<j))-1))
                if dfs(B+[v],nex,hi):return True
            return False
        if dfs([1],yes&translate(yes,1),LO[0]&(U^3)):break
    dim=max(ans)
    return dict(order=e,nonzero_outputs=len(hyp),normalized_representatives=representatives,
        counts_by_dimension=nodes,exhaustive_to_target=full,max_found=dim,basis=ans[dim])
def spectrum(k,d=35):
    # Ordered cross terms only, for a generic polynomial of degree <= d.
    p=1<<k
    M={(a+p*b)%4095 for a in range(d+1) for b in range(d+1) if a!=b}
    hist=[0]*13
    for z in range(4095):
        h=[(z<<j)%4095 in M for j in range(12)]
        best=run=0
        for v in h+h:
            run=run+1 if v else 0
            best=max(run,best)
        hist[min(best,12)]+=1
    all_rank=sum(min(i,6)*x for i,x in enumerate(hist))
    if k==6:
        # The six projected bits recover the entire norm. After extending
        # scalars use one coordinate per conjugate of GF(64).
        all_rank=6*len(M)
    return dict(k=k,e=p+1,exponents=len(M),max_run_histogram=hist,full_rank_lower=all_rank,
        projected_rank_lower=all_rank-6*70)
def independent(space):
    piv={}
    for w in space:
        while w:
            j=w.bit_length()-1
            if j in piv:w^=piv[j]
            else:piv[j]=w;break
    return list(piv.values())
def projected(row,R):
    e=row['e']
    d=gcd(e,4095)
    K=R[d]['basis'] if d!=1 else []
    # Binary dot-product masks, distinct from trace-pairing coefficients.
    masks=independent(x for x in range(4096) if all((x&k).bit_count()%2==0 for k in K))
    assert len(masks)==row['minimum_bits']
    vals=[sum((((m&power(x,e)).bit_count()&1)<<j) for j,m in enumerate(masks)) for x in range(4096)]
    assert vals[0]==0 and 0 not in vals[1:]
    # Polarization removes the affine terms of the quadratic maps.
    poly=[]
    for b in range(len(masks)):
        q=0
        for i in range(12):
            for j in range(i):
                t=vals[(1<<i)^(1<<j)]^vals[1<<i]^vals[1<<j]
                q=(q<<1)|(t>>b&1)
        poly.append(q)
    assert len(independent(poly))==len(masks)
    z=[0]*len(masks)
    for x in vals:
        for i in range(len(z)):z[i]+=(x>>i)&1
    # Positive-exponent cross terms suffice except for the norm, where
    # direct interpolation still gives 36 independent evaluations.
    k=row['k']
    m={(a+(b<<k))%4095 for a in range(36) for b in range(36) if a!=b}
    h=0
    while h+1 in m:h+=1
    batch=max(36,h)
    assert (batch>=104 if k<6 else batch==36)
    cuts=(4025-1)//batch
    def fixed(w):
        return 4025*(2*len(masks)-1)-w*cuts
    return dict(kernel_basis=K,binary_masks=masks,exact_zero_mismatches=0,
           all_field_inputs=len(vals),output_weights=z,quadratic_rank=len(independent(poly)),
           consecutive_cross_terms=h,independent_points=batch,cuts=cuts,
           charged_units_fixed_ladder={str(w):fixed(w) for w in (24,28,37,49)})
def cube_witness(r):
    # The span of {D^3} on 36 free coefficients differs from the affine
    # subspace by 106 arbitrary field coefficients. Directly evaluate the
    # corresponding binary matrix on a representative sequence of points.
    masks=r['binary_masks']
    maps=[]
    for a in range(4096):
        lines=[0]*6
        for bit in range(12):
            z=mul(a,1<<bit)
            for i,m in enumerate(masks):
                lines[i]|=((z&m).bit_count()&1)<<bit
        maps.append(lines)
    piv={};ranks={}
    alpha=1
    for point in range(1,4096):
        h=[0]*6;v=1
        for k in range(106):
            for i,q in enumerate(maps[v]):h[i]|=q<<(12*k)
            v=mul(v,alpha)
        for w in h:
            while w:
                j=w.bit_length()-1
                if j in piv:w^=piv[j]
                else:piv[j]=w;break
        if point in (1,36,104,106,144,192,256,512,4025,4095):ranks[str(point)]=len(piv)
        alpha=mul(alpha,2)
    assert alpha==1 and ranks['106']==636
    return dict(binary_rank_first_powers_of_two=ranks,order='1,2,...,2^4094 in GF(4096)')
def main():
    g=next(x for x in range(2,4096) if all(power(x,4095//p)!=1 for p in (3,5,7,13)))
    assert len({power(g,i) for i in range(4095)})==4095
    R={}
    for e in [3,5,9,65]:
        reps=[g] if e in (3,5,65) else [g,power(g,3)]
        if e==3:assert {1,2}=={(2**i)%3 for i in range(12)}
        R[e]=find(e,reps,6,e==3)
        print('VERIFIED kernel',R[e],flush=True)
    spec=[spectrum(k) for k in range(1,7)]
    for row in spec:
        d=gcd(row['e'],4095)
        r=12 if d==1 else 12-R[d]['max_found']
        row.update(minimum_bits=r,scan_T_floor=(r-1)*4025+row['projected_rank_lower'])
        row.update(projected(row,R))
    print('VERIFIED projection',[(r['e'],r['minimum_bits'],r['projected_rank_lower'],r['scan_T_floor']) for r in spec],flush=True)
    print('VERIFIED streaming',[(r['e'],r['independent_points'],r['charged_units_fixed_ladder']['24']) for r in spec],flush=True)
    cube=cube_witness(spec[0])
    print('VERIFIED binary ranks',cube,flush=True)
    doc=dict(VERIFIED=dict(generator=g,kernels=R,rank=spec,cube_example=cube),
             PROJECTED=dict(build=False,net_saving=None,new_score=None,full_Q=None,full_T=None,
                official_run=False,upload=False,
                scope='Quadratic whole-field projection, fixed map, generic 36 coefficients. Distinct test per point, fixed ladder, classical masks not discounting base costs.'))
    q=ROOT/'receipts'/'projection30.json'
    if '--fast' in sys.argv:return
    body=json.dumps(doc,ensure_ascii=False,indent=2,allow_nan=False)+'\n'
    if '--replay' in sys.argv:assert json.loads(q.read_text())==json.loads(body)
    else:q.write_text(body,encoding='utf-8')
    print('VERIFIED projection30',hashlib.sha256(q.read_bytes()).hexdigest())
if __name__=='__main__':main()
