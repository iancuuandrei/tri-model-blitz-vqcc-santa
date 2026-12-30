# SPDX-License-Identifier: Apache-2.0
"""Exact binary span of the right-hand odd moments, modulo known parity."""
from fixtures import mul,save,sys
from math import comb
from functools import lru_cache
def vector(x):
    v=0;p=x;c=mul(x,x)
    for k in range(17):
        v^=p<<(12*k)
        p=mul(p,c)
    return v
def rank(rows):
    piv={}
    for v in rows:
        while v:
            a=v.bit_length()-1
            if a in piv:v^=piv[a]
            else:piv[a]=v;break
    return len(piv)
@lru_cache(None)
def compress():
    vs=[vector(x) for x in range(2048,4096)]
    ref=vs[0]
    rows=[v^ref for v in vs]
    assert rank(vs)==199 and rank(rows)==198
    # Eliminate a 204 by 2048 matrix on its columns, retaining original pivot coordinates.
    piv={};dep=[]
    for j in range(204):
        col=sum((v>>j&1)<<i for i,v in enumerate(rows));mask=1<<j
        while col:
            k=col.bit_length()-1
            if k not in piv:
                piv[k]=(col,mask)
                break
            c,m=piv[k];col^=c;mask^=m
        if not col:dep.append((j,mask^(1<<j)))
    free=set(j for j,_ in dep)
    kept=sum(1<<j for j in range(204) if j not in free)
    assert len(dep)==6 and kept.bit_count()==198
    assert all(not m&~kept for j,m in dep)
    for r in rows:
        assert r==(r&kept)^sum(((r&m).bit_count()%2)<<j for j,m in dep)
    return ref,rows,kept,dep
def run():
    ref,rows,kept,dep=compress()
    # On singletons, D=X^35+x X^34. Quotient out any affine function of D, not just parity.
    affine=[(1<<12)|x for x in range(4096)]
    v=[0]*2048+[r^ref for r in rows]
    s=rank(affine);t=rank((a<<204)^b for a,b in zip(affine,v))
    assert t-s==198
    need=(comb(2048,17)-1).bit_length()
    print("VERIFIED right odd moments",199,t-s,"clean standalone bits at n=17",need,flush=True)
    if '--fast' not in sys.argv:
        save('subspace.json',dict(scope='Exact linear rank of the right odd moments modulo affine functions of D. The entropy count applies only to a separate clean description decodable without D.',
            positions=2048,odd_bits=204,raw_rank=199,rank_mod_affine_D=t-s,singleton_affine_rank=s,augmented_rank=t,
            constant_offset_hex=hex(ref),kept_mask_hex=hex(kept),dependencies=[[j,hex(m)] for j,m in dep],
            clean_lower_bound_17=need,number_of_seventeen_subsets=str(comb(2048,17))))
if __name__=="__main__":run()
