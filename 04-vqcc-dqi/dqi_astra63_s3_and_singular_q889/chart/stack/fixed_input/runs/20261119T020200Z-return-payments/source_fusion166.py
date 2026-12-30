# SPDX-License-Identifier: Apache-2.0
"""Fuse uY and G(u sqrt(Y)) into one native 166-product cell with a free raw-Z shear."""
import argparse,json
from functools import cache
from aligned_native import P,F,M,pack,un,pull,plus,cj,sc,kap
from aligned_wronskian import divide,coords
from rank_one_endpoint import data,chart
from paired_field_tensor import coords as field_coordinates,small_tensor,S,lift
ONE=(1,0)
ZERO=(0,0)
sq=lambda v:F.kmul(v,v)

@cache
def scalar_terms():
    co=field_coordinates();masks=small_tensor();forms=[]
    for p in range(7):
        vals=[]
        for word in co:
            v=0
            for j in reversed(range(4)):v=S.mul(v,p)^((word>>(3*j))&7)
            vals.append(v)
        for m in masks:forms.append(pull(m,vals))
    rows=[sum(((f>>i&1)&(f>>j&1))<<k for k,f in enumerate(forms))for i in range(12)for j in range(12)]
    answers=[M.mul(1<<i,1<<j)for i in range(12)for j in range(12)]
    sol=lift.solve(rows,answers,len(forms));assert sol['spans']
    out=tuple((x,x,w)for x,w in zip(forms,sol['output_vectors'])if w);assert len(out)==42
    return out

@cache
def fusion(a,initial):
    import aligned_native
    path=chart(a)if data()[a]['fully_split']else aligned_native.make(a)
    sk=F.sqrt(kap(a)^kap(0))if initial else 1
    c,d=sc(path['c'],sk),sc(path['d'],sk)
    z0,z1=ONE,(0,1);n1,n0=F.kinv(z0),F.kinv(z1)
    t0,t1=divide(cj(z0),z0),divide(cj(z1),z1)
    def shear(n):
        return plus(F.kmul(plus(c,F.kmul(d,plus(t0,t1))),n),F.kmul(F.kmul(d,F.kmul(t0,t1)),cj(n)))
    def g(v):return plus(F.kmul(c,v),F.kmul(d,cj(v)))
    def residual(z,n):return plus(g(F.kmul(sq(z),n)),F.kmul(sq(z),shear(n)))
    assert residual(z0,n1)==residual(z1,n0)==ZERO
    pair=json.loads((P/'minorcircuit_22187.json').read_text())['terms']
    bits=[F.ksqrt(un(1<<i))for i in range(24)]
    zcoords=[coords(v,z0,z1)for v in bits];ncoords=[coords(v,n0,n1)for v in bits]
    body=[]
    for k,z,n in ((0,z0,n0),(1,z1,n1)):
        zvals=[v[k]for v in zcoords];nvals=[v[k]for v in ncoords]
        ordinary=plus(F.kmul(z,n),ONE);mixed=residual(z,n)
        for nm,zm,w in pair:
            # The low scalar answer is n*z, while the high one is n*z^2.
            lo,hi=w&4095,w>>12
            out=pack(sq(sc(ordinary,lo)))|(pack(sc(mixed,hi))<<24)
            body.append((pull(zm,zvals),pull(nm,nvals),out))
    sx=[x^y for x,y in zcoords];sy=[x^y for x,y in ncoords]
    for l,r,w in scalar_terms():body.append((pull(l,sx),pull(r,sy),pack(sq(sc(ONE,w)))))
    assert len(body)==166 and all(x and y and w for x,y,w in body)
    linear_shear=tuple(pack(shear(v))for v in bits)
    correction=[(x,y,w>>24)for x,y,w in body if w>>24]
    for i in range(24):
        for j in range(24):
            u,Y=un(1<<i),un(1<<j);syn=0
            for l,r,w in body:
                if (l>>i)&(r>>j)&1:syn^=w
            true=F.kmul(u,Y);marked=plus(un(syn>>24),F.kmul(u,un(linear_shear[j])))
            assert un(syn&0xffffff)==true and marked==g(F.kmul(u,F.ksqrt(Y)))
    return tuple(body),linear_shear
def main():
    out=[]
    for a in range(7,17):
        for initial in (False,True):
            terms,shear=fusion(a,initial);old=99+(84 if data()[a]['fully_split']else 99);out.append(dict(node=a,initial=initial,old=old,new=len(terms),saving=old-len(terms),verified_all_576_input_pairs=True))
    rep=dict(cells=out,single_edge_sum=sum(x['saving']for x in out if x['initial']),both_edge_sum=sum(x['saving']for x in out),native_wiring='The first output is uY in its original binary representation. Apply the supplied 24-column Y->L(sqrt(Y)) shear on raw Z before multiplying. The upper output XORs the remaining R directly into uZ. HMR phases must account for the raw Z shear and old-output correction.',stock_scalar=42,pair_witness='minorcircuit_22187.json');(P/'source_fusion166.json').write_text(json.dumps(rep,indent=1)+'\n');print(rep['single_edge_sum'],rep['both_edge_sum'],flush=True)
if __name__=='__main__':main()
