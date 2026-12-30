# SPDX-License-Identifier: Apache-2.0
"""Degree witnesses by affine hyperplanes of one varying root. Uses no sampled input data."""
from pathlib import Path
import random,json,hashlib
BASE=Path(__file__).resolve().parents[1]
EXP=[0]*8190
LOG=[-1]*4096
x=1
for i in range(4095):
    EXP[i]=EXP[i+4095]=x;LOG[x]=i
    x=(x<<1)^(0x1053 if x>=2048 else 0)
assert x==1 and len(set(EXP))==4095
def product(x,y):return 0 if not x or not y else EXP[LOG[x]+LOG[y]]
def plus(p,y):
    # Polynomial p times X+y. The leading 1 is explicit.
    z=[0]+p
    for i,c in enumerate(p):z[i]^=product(c,y)
    return z
def pack(v):
    w=0
    for x in reversed(v):w=(w<<12)|x
    return w
def insert(row,basis):
    while row:
        pivot=row.bit_length()-1
        if pivot not in basis:basis[pivot]=row;return True
        row^=basis[pivot]
    return False
def poly(roots):
    p=[1]
    for v in roots:p=plus(p,v)
    return p
def run():
    seed=435035
    rng=random.Random(seed)
    ranks={r:{} for r in range(3,36,2)}
    records=[];hashes={r:hashlib.sha256() for r in ranks}
    for it in range(2400):
        m=rng.randrange(1,4096);v=rng.randrange(2)
        def inside(x):return ((x&m).bit_count()&1)==v
        # The fixed roots are all strictly positive and off the chosen affine hyperplane.
        # Only the part below the second fixed root enters the top derivative.
        t=rng.randrange(2,2010)
        b=next(j for j in range(t,4096) if not inside(j))
        a=rng.randrange(1,b)
        while a>0 and inside(a):a-=1
        if not a:continue
        d=0
        for z in range(b):
            if inside(z):d^=z^b
        if not d:continue
        assert 0<d<4
        roots=[]
        while len(roots)<32:
            j=rng.randrange(b+1,4096)
            if j not in roots and not inside(j):roots.append(j)
        assert not inside(a) and not inside(b) and a<b<min(roots)
        # Fill positions 3..r by extending the same basis for all odd degrees.
        q=[1];a_d=product(a,d)
        used=[]
        for r,B in ranks.items():
            if r>3:
                q=plus(q,roots[r-5]);q=plus(q,roots[r-4])
            assert len(q)==r-2 and q[-1]==1
            if len(B)==12*(r-1)-10:continue
            vect=[d,a_d]+[product(d,c) for c in q]
            assert vect[-1]==vect[0]
            row=pack(vect[:-1])
            if insert(row,B):
                hashes[r].update(row.to_bytes((12*(r-1)+7)//8,"little"))
                used.append(r)
        if used:records.append((m,v,a,b,roots,d,used))
        if all(len(B)==12*(r-1)-10 for r,B in ranks.items()):break
    print("ranks",[(r,len(B),12*(r-1)-10) for r,B in ranks.items()],len(records),it,flush=True)
    # Independent exhaustive summation on the 2048 points for selected examples.
    checks=0
    for group in (records[0],records[len(records)//2],records[-1]):
        m,v,a,b,roots,d,_=group
        free=[x for x in range(4096) if ((x&m).bit_count()&1)==v]
        assert len(free)==2048 and set(free).isdisjoint([a,b]+roots)
        for r in (3,5,17,35):
            q=poly(roots[:r-3]);fixed=poly([a,b]+roots[:r-3])
            xi=xo=0
            for z in free:
                s,p=sorted([a,b,z])[:2]
                co=plus(q,max(z,b))
                xi^=pack(plus(fixed,z)[:-1])
                xo^=pack([s^p,product(s,p)]+co[:-1])
            assert xi==0 and xo==pack([d,product(d,a)]+[product(d,c) for c in q])
            checks+=1
    assert all(len(B)==12*(r-1)-10 for r,B in ranks.items())
    # Adjoin nested smaller cubes. The j-th one has a single varying label below b.
    extra=[]
    for j in range(1,10):
        a,b,d=1,2<<(j),3<<j
        domain=list(range(1<<j,4096,2<<j))
        assert len(domain)==1<<(11-j)
        assert [x for x in domain if x<b]==[1<<j]
        delta=0
        for x in domain:delta^=min(x,b)
        assert delta==d
        for r,B in ranks.items():

            fixed=[x for x in range(4001,4096) if x not in domain][:r-3]
            assert len(fixed)==r-3 and set([a,b]+fixed).isdisjoint(domain)
            q=poly(fixed)
            assert insert(pack([d,product(d,a)]+[product(d,c) for c in q[:-1]]),B)
            assert len(B)==12*(r-1)-10+j
        extra.append([j,11-j,d])
    # The upper bit of s is affine on every one-root family. Let three roots move instead.
    from itertools import combinations
    field=[0]+EXP[:4095:273]
    assert len(set(field))==16
    triples=[tuple(sorted(t)) for t in combinations(field,3) if max(t)<4064]
    seen={};witness=None
    for A in triples:
        pa=poly(A)[:-1]
        topa=(A[0]^A[1])>>11
        for B in triples:
            if B>=A:continue
            pb=poly(B)[:-1]
            key=pack([x^y for x,y in zip(pa,pb)])
            top=topa^((B[0]^B[1])>>11)
            if key in seen and seen[key][0]!=top:
                witness=[A,B,*seen[key][1:]]
                break
            seen[key]=(top,A,B)
        if witness:break
    assert witness and len(set(witness))==4
    for r,V in ranks.items():
        xi=xo=0
        for A in witness:
            roots=list(A)+list(range(4064,4064+r-3))
            xi^=pack(poly(roots)[:-1])
            xo^=pack([roots[0]^roots[1],product(roots[0],roots[1])]+poly(roots[2:])[:-1])
        assert xi==0 and (xo>>11)&1 and insert(xo&((1<<(12*(r-1)))-1),V)
        assert len(V)==12*(r-1)
    print("VERIFIED cubic parallelogram",witness)
    summary=dict(scope="canonical F_r, all weights allowed. Linear output rank modulo arbitrary binary input polynomials of degree at most 10.",
        seed=seed,hyperplanes_with_rank_gain=len(records),full_hyperplane_controls=checks,
        summed_evaluations=checks*2048,hyperplane_rank={r:12*(r-1)-10 for r in ranks},affine_quotient_rank={r:len(B) for r,B in ranks.items()},lower_degree_extensions=extra,top_s_witness=witness,
        rank_witness_digests={r:h.hexdigest() for r,h in hashes.items()},
        derivative_records_sha256=hashlib.sha256(json.dumps(records,separators=(',',':')).encode()).hexdigest(),
        nonlinear_depth_min=4)
    (BASE/'receipts'/'degree11.json').write_text(json.dumps({"VERIFIED":summary},indent=2)+"\n",encoding="utf-8")
if __name__=="__main__":run()
