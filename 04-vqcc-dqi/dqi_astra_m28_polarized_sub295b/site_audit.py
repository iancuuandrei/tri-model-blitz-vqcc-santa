# SPDX-License-Identifier: Apache-2.0
"""Offline verification of the full quadratic maps, and comparisons for the actual batches."""
from pathlib import Path
import ast,json,re,itertools
from polar24 import mult,add,schedule,GF4
here=Path(__file__).resolve().parent
def rank(vec):
    d={}
    for v in vec:
        while v:
            h=v.bit_length()-1
            if h in d:v^=d[h]
            else:d[h]=v;break
    return len(d)
def cross(sol,x,y):
    return add(w for a,b,c,d,w in sol if ((x&a).bit_count()^(y&b).bit_count())&1 and ((x&c).bit_count()^(y&d).bit_count())&1)
def polar(fun,a,b):return fun(a)^fun(b)^fun(a^b)^fun(0)
def check(sol,n,target):
    qx=lambda x:cross(sol,x,0)
    qy=lambda y:cross(sol,0,y)
    for x,y in itertools.product(range(1<<n),repeat=2):
        assert cross(sol,x,y)^qx(x)^qy(y)==target(x,y)
    def r(fun):
        return rank([polar(fun,1<<i,1<<j) for i in range(n) for j in range(i)])
    return dict(pairs=1<<(2*n),cross=len(sol),left_span=r(qx),right_span=r(qy),
                separate_self_lower_bound=len(sol)+r(qx)+r(qy))
def aligned(xy,uv):
    x,y=xy&3,xy>>2
    u,v=uv&3,uv>>2
    cr=GF4(GF4(x^y,x^y),u^v)
    return GF4(x,u) | GF4(y,v)<<2 | (GF4(GF4(x,x),u)^cr)<<4 | (GF4(GF4(y,y),v)^cr)<<6
def audit():
    lines=(here/'receipts/multi.log').read_text().splitlines()
    def solution(name,r):
        line,=[v for v in lines if f'VERIFIED WITNESS ({name}, R={r}):' in v]
        return ast.literal_eval(line.split(': ',1)[1])
    targets={}
    for n,r,mod in [(3,6,11),(4,10,19)]:
        label=f'GF{2**n}_sqpair'
        def paired(x,y):
            return mult(x,y,mod) | mult(mult(x,x,mod),y,mod)<<n
        targets[label]=check(solution(label,r),n,paired)
    targets['GF4_aligned_pol']=check(solution('GF4_aligned_pol',9),4,aligned)
    gf16=json.loads((here/'witness.json').read_text())['cross']
    targets['GF16_mul']=check(gf16,4,mult)
    # A nonzero tiny input pair annihilates both putative product outputs of
    # the aligned test. Multiplication in the physical quadratic field has no such pair.
    defect=next((x,y) for x in range(1,16) for y in range(1,16) if aligned(x,y)>>4==0)
    targets['aligned_zero_divisor']=dict(x=defect[0],y=defect[1],output=aligned(*defect))
    targets['timeouts']=[s.split(' (')[0] for s in lines if 'TIMEOUT' in s]
    # Count the actual GF16 orbit of self-corrections after evaluating the unit pencil.
    def row(p):
        def fun(z):return cross(gf16,(z&15)^mult(z>>4,p),0)
        terms=[polar(fun,1<<i,1<<j) for i in range(8) for j in range(i)]
        return [sum((v>>k&1)<<idx for idx,v in enumerate(terms)) for k in range(4)]
    mats=[row(p) for p in list(range(1,16))+[0]]
    costs=[]
    for m in range(1,16,2):
        dim=rank(sum(mats[:m],[]))
        # The inherited basis has 16 gates per place per pencil, independent of m.
        pol=95*m+240
        costs.append(dict(m=m,ordinary=126*m,polar=pol,lower_bound_in_leaf_model=95*m+15*dim,orbit_dim=dim,chosen=min(126*m,pol)))
    assert 2*sum(x['ordinary']-x['chosen'] for x in costs)==1056
    targets['triples']=costs
    targets['K_sites']={str(k):schedule(1,k) for k in (1,2,3,4)}
    # Aligned entrance and exit each cost 84. Each remaining old-double
    # at this node costs 2*166 in place of (84+99) + 3*62.
    targets['aligned_cost_delta_per_traversal']={str(a):168-(a-2)*(183+186-332) for a in range(3,17)}
    assert min(a for a in range(3,17) if targets['aligned_cost_delta_per_traversal'][str(a)]<0)==7
    targets['synthesis']={'prefix':sum((r+2)*42 for r in range(2,35)),'return':sum(r*42+340 for r in range(2,35))}
    return targets
if __name__=='__main__':print(json.dumps(audit(),indent=2))

