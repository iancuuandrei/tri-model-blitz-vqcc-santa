# SPDX-License-Identifier: Apache-2.0
"""Can a fixed per-word coarsening of D accompany the high-coordinate product F?"""
from tower import ELEM
from fixtures import mul,save,sys
from tail import power
from collections import Counter
import hashlib
def run():
    base=list(map(int,ELEM[1:64]))
    inv=[0]+[power(k,4094) for k in range(1,4096)]
    missing=[];witness=[];sizes=Counter()
    for h in range(1,4096):
        piv={}
        for i,d in enumerate(base):
            s=d^mul(h,inv[d])
            if not s:continue
            u=mul(inv[s],inv[s])
            v=1<<i
            while u:
                p=u.bit_length()-1
                if p not in piv:
                    piv[p]=u,v
                    break
                a,b=piv[p];u^=a;v^=b
            if not u and v.bit_count()%2:
                sizes[v.bit_count()]+=1;witness.append(v)
                break
        else:missing.append(h)
    assert not missing and len(witness)==4095
    for h,v in enumerate(witness,1):
        a=0
        for i,d in enumerate(base):
            if v>>i&1:
                s=d^mul(h,inv[d]);assert s
                a^=mul(inv[s],inv[s])
        assert a==0 and v.bit_count()%2
    return dict(nonzero_differences=len(witness),odd_relation_sizes=dict(sorted(sizes.items())),
                witness_sha256=hashlib.sha256(b''.join(v.to_bytes(8,'little') for v in witness)).hexdigest())



import itertools
def spaces(k):
    for piv in itertools.combinations(range(6),k):
        opts=[]
        for i in piv:
            fixed=sum((1<<j) for j in piv if j<i)
            opts.append([int(ELEM[(1<<i)^v]) for v in range(1<<i) if not v&fixed])
        yield from itertools.product(*opts)
def image(basis):
    q=list(range(4096))
    for b in basis:
        a=q[b];assert a
        q=[mul(x,x^a) for x in q]
    return q

def main():
    from cover import run as cosets
    from oddtest import verify as more
    d=run();rows=cosets();odd=more()
    assert all(r['missing']==0 for r in rows)
    positions=[r['coordinate'] for r in rows]
    print('VERIFIED all nonzero pairs in each coefficient',positions,flush=True)
    if '--fast' not in sys.argv:
        save('obstruction.json',dict(scope="Finite obstruction for fixed per-coefficient codes (D_i only) accompanying the projected F and unmodified N. Does not cover mixed codes or conditionally chosen coordinates.",
              field='0x1053',positions=positions,ordered_pairs_per_coordinate=4095*4094,minimum_bits_each=12,coordinate_33_independent_proof=d,
              additive=rows,additional_affine_only=odd))
if __name__=="__main__":main()
