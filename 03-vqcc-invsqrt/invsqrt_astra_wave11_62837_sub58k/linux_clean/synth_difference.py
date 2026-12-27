# SPDX-License-Identifier: Apache-2.0
"""Optional rediscovery of the three-product selected carry difference."""
import numpy as np
from minand_struct import solve_cegar,evaluate
from formulae import res_f0,res_d
from residue import carry_pair
from folded import correction
from scale import cols

def hidden(u,g):
    v=list(u)
    for o in g['gates']:
        a,b=[sum(v[i] for i in o[j])&1 for j in ('left','right')]
        v.append(a&b)
    return v

def synthesize():
    p=np.arange(-262144,262144,dtype=np.int64)
    t=p>>7
    y=2*p+correction()[t+2048]
    keep=(y<524288)&(y>=-524288)&((y^p)>=0)
    k=(y>>8)-t
    z=cols(((y>>8)^(y>>23))>>6,5)+[y>>7&1,k&1]
    codes=sum(x[keep]<<j for j,x in enumerate(z))
    pairs={}
    for i in np.unique(codes).tolist():
        if not i&32:continue
        X=[i>>j&1 for j in [0,1,2,3,4,6]]
        # Preserve the first three products from the base cofactor.
        args=tuple(hidden(X,res_f0)[:-1])
        pairs[args]=evaluate(res_d,6,X)
        assert pairs[args][0]==evaluate(carry_pair,6,X)[1]
    assert len(pairs)==55
    prog,n=solve_cegar(pairs,9,1,3,'cadical195',
                      allowed={i:set(range(i)) for i in range(3)})
    assert prog and all(evaluate(prog,9,a)==b for a,b in pairs.items())
    print('Selected addresses',len(pairs),'constraints used',n)
    print(prog)
if __name__=='__main__':synthesize()
