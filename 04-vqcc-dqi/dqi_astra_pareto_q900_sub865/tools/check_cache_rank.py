# SPDX-License-Identifier: Apache-2.0
"""Exact quadratic coefficient audit of the selected polarization witnesses.

Model: a persistent bit can be read linearly into any number of outputs.
A rank bound on complete correction vectors is not a bound for nonlinear
decoding, partial caching or changing the multiplication schedule.
"""
from pathlib import Path
import json,sys,itertools
root=Path(__file__).resolve().parents[1]
src=root/'src'
sys.path[:0]=[str(root/'tmp/local_builder'),str(src),str(src/'stack/code')]
import test_arithmetic
import polarized_gf16_kernels as p
from neon_kernels import gf4096_lift_data, _gf4_mul
def rank(rows):
    basis={}
    for x in rows:
        while x:
            k=x.bit_length()-1
            if k not in basis:
                basis[k]=x;break
            x^=basis[k]
    return len(basis)
def mixed(terms,z):
    o=0
    for u,v,w in terms:
        if ((u&z).bit_count() & (v&z).bit_count())&1:o^=w
    return o
def linear(cols,z):
    y=0
    for i,c in enumerate(cols):
        if z>>i&1:y^=c
    return y
def rows(terms,ins,outs):
    # For A(z) B(z), the coefficient at z_i z_j is A_i B_j + B_i A_j.
    vec=[0]*outs
    for a,b,w in terms:
        val=0
        for bit,(i,j) in enumerate(itertools.combinations(range(ins),2)):
            if ((a>>i)&(b>>j)^(b>>i)&(a>>j))&1:val|=1<<bit
        while w:
            x=w&-w
            vec[x.bit_length()-1]^=val
            w^=x
    return vec
def vectors(n):
    yield 0
    for i in range(n):
        yield 1<<i
        for j in range(i):yield (1<<j)|(1<<i)
def main():
    m=json.loads((src/'stack/fusion_counts.json').read_text())
    t=p.gf16_polarized_lift_data()
    mixed_t=t['cross_terms']; rg=t['g_cancel'];qu=t['u_cancel']
    assert (len(mixed_t),len(rg),len(qu))==(25,20,80)
    g_rank=rank(rows(rg,12,12))
    components=[]
    checks=0
    for pt,label in zip(t['pts'][:16],t['p_labels'][:16],strict=True):
        u_t=[(i,j,w[label]) for i,j,w in qu]
        components.append(rows(u_t,24,12))
        for z in vectors(36):
            u=z&0xffffff;g=z>>24; v=(u&4095)^p.F12.mul(pt,u>>12)
            y=mixed(mixed_t,v|(g<<12))^mixed(u_t,u)^mixed(rg,g)
            y^=linear(t['g_lin_cols'],g)^linear(t['u_lin_cols_by_p'][label],u)
            assert y==p.F12.mul(v,g),(pt,z)
            checks+=1
    assert checks==16*(1+36+36*35//2)
    triples=[]
    for size in (15,13,11,9,7,5,3,1):
        dim=rank(sum(components[:size],[]))
        static=95*size+240
        used=m.get('xform3_m'+str(size),0)
        assert used==(2 if size>=9 else 0)
        triples.append(dict(length=size,polarized_calls=used,ordinary=126*size,polarized=static,
             one_unit_quadratic_rank=dim,three_distinct_unit_rank=3*dim,one_operand_rank=g_rank,
             pure_terms_per_call=240+size*20))
    assert m['xform3_saved']==sum(x['polarized_calls']*(x['ordinary']-x['polarized']) for x in triples)
    # The two mixed GF(4) planes in the Arena M28 study, with their two pure corrections.
    planes=[(3|(1<<2),1|(3<<2),3),(3|(2<<2),1|(1<<2),1)]
    for a,b in itertools.product(range(4),repeat=2):
        assert mixed(planes,a|(b<<2))^mixed(planes,a)^mixed(planes,b<<2)==_gf4_mul(a,b)
    d=gf4096_lift_data()
    cnt=0
    for z in vectors(36):
        a,b,g=z&4095,(z>>12)&4095,z>>24
        val=mixed(d['pair_terms'],z)^mixed(d['cancel_terms'],z)^linear(d['lin_a_cols'],a)^linear(d['lin_b_cols'],b)
        assert val==p.F12.mul(a,g)^(p.F12.mul(b,g)<<12)
        cnt+=1
    assert m['pair70_border']==2
    border=dict(mixed_terms=len(d['pair_terms']),one_setup=len(d['cancel_terms']),rank=rank(rows(d['cancel_terms'],24,24)),
                batch_size=17,calls=2,scalar_total=2*84*17,paired_total=2*(len(d['pair_terms'])*17+len(d['cancel_terms'])))
    # An optimistic grant of perfect cross-pass reuse at the selected sites.
    hypothetical=sum(x['pure_terms_per_call'] for x in triples if x['polarized_calls'])+border['one_setup']
    assert hypothetical==1948
    out=dict(gf16_coefficient_tests=checks,gf4_leaf_pairs=16,gf4_lift_coefficient_tests=cnt,
          triples=triples,border=border,already_saved_vs_scalar=m['xform3_saved']+border['scalar_total']-border['paired_total'],
          optimistic_extra_saving_from_removing_all_second_pass_pure_terms=hypothetical,
          scope='Only the eight selected triple transforms and two 17-term border calls. Grant identical forward/return operands and free cleanup for this ceiling. Ranks assume unrestricted inputs and linear readout of the complete quadratic corrections.')
    with (root/'evidence/cache_rank.json').open('x') as f:json.dump(out,f,indent=2)
    print(json.dumps(out,indent=2))
if __name__=='__main__':main()

