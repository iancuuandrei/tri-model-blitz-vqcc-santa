# SPDX-License-Identifier: Apache-2.0
"""Exact audit of variable sharing inside the chosen GF(16) correction spaces.

All matrices represent polarizations of quadratic Boolean functions modulo
linear maps. A single AND of linear forms has alternating rank two or zero.
A gate using a matrix outside the specified span is not covered.
"""
from functools import cache
from collections import Counter
import json
from site_audit import rank
from polarized_gf16_kernels import F12, gf16_polarized_lift_data, gf16_subfield_embedding

@cache
def scatter(a,n):
    return sum(1<<(i*n) for i in range(n) if (a>>i)&1)

def wedge(a,b,n):
    return (scatter(a,n)*b) ^ (scatter(b,n)*a)

def basis(seq):
    piv={}
    for x in seq:
        while x:
            m=x.bit_length()
            if m not in piv:
                piv[m]=x
                break
            x^=piv[m]
    return tuple(piv.values())

def gray(mats):
    cur=label=0
    for step in range(1,1<<len(mats)):
        flip=step&-step
        label^=flip
        cur^=mats[flip.bit_length()-1]
        yield label,cur

def rank_two_check(groups):
    # A nonzero alternating matrix M of rank two satisfies M = M_i wedge M_j
    # for any i,j with M_ij = 1. This follows by restriction to rows i and j.
    lifted=sum(groups,())
    assert len(groups)==5 and all(len(g)==4 for g in groups)
    assert rank(lifted)==len(lifted)==20
    expanded=[scatter(a,12) for a in range(4096)]
    counts=Counter()
    for label,q in gray(lifted):
        first=((q&-q).bit_length()-1)//12
        a=(q>>(12*first))&4095
        second=(a&-a).bit_length()-1
        b=(q>>(12*second))&4095
        if q==((expanded[a]*b)^(expanded[b]*a)):
            counts[sum(bool((label>>(4*j))&15) for j in range(5))]+=1
    return dict(dimension=len(lifted),nonzero_enumerated=(1<<len(lifted))-1,
                decomposable_by_number_of_places=dict(sorted(counts.items())))

def slices(groups):
    _,phi,_,_=gf16_subfield_embedding()
    # Restrict independent 12-bit variables to (z,t*z) and (0,z).
    transforms=[[F12.mul(c,1<<k) for k in range(12)] for c in phi]
    @cache
    def restrict(x,t):
        if t==16:return x>>12
        return (x&4095)^sum(((v&(x>>12)).bit_count()&1)<<j for j,v in enumerate(transforms[t]))
    byplace=[]
    histograms=[]
    for group in groups:
        rows=[tuple(wedge(restrict(a,t),restrict(b,t),12) for t in range(17)) for a,b,w in group]
        small=basis(x for row in rows for x in row)
        assert len(small)==4
        byplace.append(small)
        coord={0:0,**{v:k for k,v in gray(small)}}
        packed=[sum(coord[v]<<(4*t) for t,v in enumerate(row)) for row in rows]
        nz_mask=sum(1<<(4*t) for t in range(17))
        freq=Counter()
        for _,q in gray(packed):
            v=q|(q>>1)
            freq[((v|(v>>2))&nz_mask).bit_count()]+=1
        assert sum(freq.values())==65535
        histograms.append(dict(sorted(freq.items())))
    return byplace,histograms

def main():
    data=gf16_polarized_lift_data()
    g=data['g_cancel']
    u=data['u_cancel']
    assert len(g)==20 and len(u)==80 and len(data['cross_terms'])==25
    ggroups=[tuple(wedge(a,b,12) for a,b,w in g[i:i+4]) for i in range(0,20,4)]
    ugroups=[u[i:i+16] for i in range(0,80,16)]
    assert rank([wedge(a,b,24) for a,b,w in u])==80
    usmall,hist=slices(ugroups)
    printout={'g':rank_two_check(ggroups),'u_projection':rank_two_check(usmall),
              'u_slices_nonzero_by_place':hist,'minimum_nonzero_slices':min(min(h) for h in hist)}
    printout['g_output_ranks']=[rank([w for a,b,w in g[j:j+4]]) for j in range(0,20,4)]
    printout['u_output_ranks']={}
    for m in (5,7,9,11,13,15):
        ranks=[rank([sum(w[t+1]<<(12*t) for t in range(m)) for a,b,w in group]) for group in ugroups]
        printout['u_output_ranks'][m]=ranks
    unique_g=set(printout['g']['decomposable_by_number_of_places'])=={1}
    unique_u=set(printout['u_projection']['decomposable_by_number_of_places'])=={1}
    # If two distinct places were active, their sets of nonzero slices would
    # meet. The restriction on that slice would then have rank at least four.
    local=unique_g and unique_u and printout['minimum_nonzero_slices']*2>17
    printout['all_decomposable_elements_are_local']=local
    if local:
        assert printout['g_output_ranks']==[4]*5
        assert all(r==[16]*5 for r in printout['u_output_ranks'].values())
        printout['within_chosen_correction_spans']={'g_minimum':20,'u_minimum_per_unit':80,
            'three_unit_cost_for_m_at_least_5':'95*m + 240'}
    print(json.dumps(printout,indent=2))

if __name__=='__main__':main()
