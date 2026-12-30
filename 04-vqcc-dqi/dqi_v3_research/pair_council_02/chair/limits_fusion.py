# SPDX-License-Identifier: Apache-2.0
"""Independent scope checks for two claims in the fusion report."""
from pathlib import Path
import math,json,random
from boolean import mul
from retain import div
root=Path(__file__).resolve().parents[1]
def rank(A):
    r=0
    for j in range(len(A[0])):
        p=next((k for k in range(r,len(A)) if A[k][j]),None)
        if p is None:continue
        A[p],A[r]=A[r],A[p]
        scale=div(1,A[r][j])
        A[r]=[mul(v,scale) for v in A[r]]
        for k in range(r+1,len(A)):
            c=A[k][j]
            if c:A[k]=[x^mul(c,y) for x,y in zip(A[k],A[r])]
        r+=1
    return r
def rank_witness(z,B):
    row=[1]*(35-B)
    A=[]
    for j in range(B):
        A.append(row)
        row=[mul(v,w^z[j]) for v,w in zip(row,z[B:])]
    return rank(A)
def parity(a,b):return (a&b).bit_count()&1
def check():
    # If slot 0 is 4061, there is exactly one possible sorted support incl. padding.
    # An invertible shear exchanges information between two slots, while every
    # transformed mask can still be read from its own key and the classical table.
    first=4095-35+1
    assert first==4061 and math.comb(4095-first,34)==1
    for active in (False,True):
        for i in range(24):
            for j in range(24):
                g0=(1<<i)&4095;g1=(1<<i)>>12
                m0=(1<<j)&4095;m1=(1<<j)>>12
                c0=g0;c1=g1^(g0 if active else 0)
                tm0=m0^(m1 if active else 0);tm1=m1
                assert (parity(c0,tm0)^parity(c1,tm1))==(parity(g0,m0)^parity(g1,m1))
    # Newton is not separable on the two genuine supports below.
    masks={1:1,2:0,3:0}
    newton=[div(masks[x]^masks[3],x^3) for x in (1,2)]
    assert newton==[2089,0]
    rng=random.Random(27435)
    sets=[list(range(1,36)),list(range(4061,4096)),sorted(rng.sample(range(1,4096),35))]
    ranks={}
    for B in range(1,35):
        values=[rank_witness(points,B) for points in sets]
        assert values==[min(B,35-B)]*len(sets)
        ranks[B]=values[0]
    v=dict(scope="Distinct nodes. Rank follows from a change of basis to the first min(B,35-B) monomials. The mask counterexample uses 35 sorted slots with left zero padding.",
           old_full_rank_fails_at=18,correct_rank_by_B=ranks,rank_examples=len(sets)*34,
           forced_first=first,forced_next=first+1,shear_mask_basis_equations=2*24*24,mask_errors=0,
           newton_second_output_for_fixed_terminal_3=newton,
           dense_uncompressed_pair_mask_table_bits=12*math.comb(4095,2))
    (root/'receipts'/'fusion_limits.json').write_text(json.dumps({"VERIFIED":v},indent=2)+'\n',encoding='utf-8')
    print("VERIFIED mask counterexample and",v['rank_examples'],"coupling ranks")
if __name__=="__main__":check()
