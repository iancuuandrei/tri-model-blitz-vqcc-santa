# SPDX-License-Identifier: Apache-2.0
"""Single signed sum and exact width constraints on the five-row accumulator.
Test whether delaying sign extension can reduce the two-residue cost of the lift.
No gate profiles are imported.
"""
from functools import reduce
from itertools import permutations,combinations
import numpy as np
from folded import correction
from prefix import compact,anf
import json
def strings(t):
    Z=[None]+[(t>>(12-i))&1 for i in range(1,13)]
    s=Z[1]
    D,B,A=[s^Z[i] for i in [4,3,2]]
    a,b=[1^Z[5]^Z[i] for i in (7,6)]
    x=(A&D)^s;y=(A&B)^s
    # Carry-save merge of the cube with the shortest quadratic row.
    # Deliberately retain exact integers here so all truncations can be checked.
    v=b&y;r=v&(1^s)
    tail=2*(a+x+2*(b^y)+4*(v^s^1)+8*(1^r)+16*r)
    parity=((A^D^1)&(A^D^1^B))^1^D^B^s
    terms={}
    for i in range(1,5):
        dig=[Z[j]^Z[i]^int(i!=1) for j in range(13-i,i,-1)][:10]
        extra={4:(Z[5]^Z[8]^1)+64,3:(Z[6]^Z[7]^1),2:1,1:s}[i]
        terms[i]=sum(z<<j for j,z in enumerate(dig))+extra
    terms[5]=tail
    return parity,terms
def main():
    t=np.arange(-2048,2048,dtype=np.int64)
    parity,terms=strings(t)
    h=correction()
    base=parity+sum(terms.values())+256
    assert np.all(((base^h)&1022)==0)
    # Plo ranges over the complete unsigned seven-bit interval.
    # The span is invariant under any constant offset per prefix.
    bounds={}
    for n in range(1,6):
        for sub in combinations(range(1,6),n):
            v=parity+sum(terms[j] for j in sub)
            # Width is capped at ten since the required answer is modulo 1024.
            span=int(v.max()-v.min()+254)
            width=min(10,span.bit_length())
            bounds[sub]=[span,width]
    results=[]
    for order in permutations(range(1,6)):
        widths=[bounds[tuple(sorted(order[:i]))][1] for i in range(1,6)]
        results.append((sum(widths),widths,order))
    p=np.arange(-262144,262144,dtype=np.int64)
    u=2*p+h[(p>>7)+2048];c=(u>>8)-(p>>7)
    keep=(u>=-524288)&(u<524288)&((u^p)>=0)
    data={}
    for mode,t0 in [('before',p>>7),('after',u>>8)]:
        mag=t0^(t0>>15)
        low=u>>7&1
        for n in range(2,7):
            z=(mag>>(11-n))[keep]
            for bit in (False,True):
                inputs=[(z>>j)&1 for j in range(n)]+[(c[keep]&1)]+([low[keep]] if bit else [])
                y=(c[keep]>>1)&1
                key=sum(d<<j for j,d in enumerate(inputs))
                addr=np.unique(key)
                conflicts=len(np.unique(2*key+y))-len(addr)
                data[mode+'_'+str(n)+'_'+str(int(bit))]=dict(keys=len(addr),conflicts=conflicts)
    print(json.dumps(dict(prefix_cost_model='constant centering with arbitrary signed bias, modulo 1024 finish',
                   signed_patterns=len(t),low_word_mismatches=0,orders=len(results),best=min(results),
                   base=next(q for q in results if q[-1]==(5,4,3,2,1)),
                   prefix_spans={''.join(map(str,k)):v for k,v in bounds.items()},
                   sign_preserving_words=int(keep.sum()),carry_bit_identification=data),indent=2))
if __name__=='__main__':main()
