# SPDX-License-Identifier: Apache-2.0
"""Certify a mixed-output rank floor on live rectangles, at fixed order and sign gauge."""
from angles import *
import json,sys,hashlib
from itertools import combinations
def rank_witness(d,valid,b):
    # For any separable corrections r(low) + s(high) the four values sum to zero.
    # Thus every rectangle of four entirely live cells is a forced mixed value.
    width=1<<b
    flat=[sum(int(x)<<(7*j) for j,x in enumerate(row)) for row in d]
    banks=[]
    for base in range(0,len(d),width):
        banks.append({j:base+j for j in range(width) if base+j<len(d) and valid[base+j]})
    basis={}
    support=[]
    for a,c in combinations(banks,2):
        hit=sorted(set(a).intersection(c))
        if len(hit)<2:continue
        x=hit[0]
        for y in hit[1:]:
            p,q,r,s=a[x],c[x],a[y],c[y]
            v=flat[p]^flat[q]^flat[r]^flat[s]
            while v:
                i=v.bit_length()-1
                if i not in basis:
                    basis[i]=v
                    support.append([p,q,r,s])
                    break
                v^=basis[i]
            if len(basis)==30:return support
    return support
def analyze(f):
    z=np.load(f,allow_pickle=False)
    w=z['angle_words'];E=z['tree_edges']
    assert np.all((0<=w)&(w<64)) and w.shape==(1219,75)
    live=np.zeros((len(w),n),bool);live[:,0]=True
    dead=np.empty_like(w,dtype=bool)
    for k,(a,b) in enumerate(E):
        dead[:,k]=~live[:,a]
        live[:,b]=live[:,a] & (w[:,k]%64!=0)
        live[:,a]&=w[:,k]%64!=32
    rng=np.random.default_rng(20261226)
    trial=w.copy()
    trial[dead]=rng.integers(0,128,int(dead.sum()))
    original=math.reconstruct_u_vectors(w/64,E)
    altered=math.reconstruct_u_vectors(trial/64,E)
    dev=float(np.max(abs(original-altered)))
    assert dev<1.e-13
    report=dict(file=Path(f).name,sha256=hashlib.sha256(Path(f).read_bytes()).hexdigest(),
                dead=int(dead.sum()),cells=w.size,random_check_max=dev,loaders=[])
    for k in range(15):
        p=k*5
        d=w[:,p:p+5]^(w[:,p-5:p] if k else 0)
        valid=~dead[:,max(0,p-5):p+5].any(1)
        support={str(b):rank_witness(d,valid,b) for b in (3,4)}
        counts=[len(s) for s in support.values()]
        report['loaders'].append(dict(k=k,dead=int(dead[:,p:p+5].sum()),live_addresses=int(valid.sum()),
            rank_floor=counts,witness=support))
        print(k,int(valid.sum()),counts,flush=True)
    Path('live-rectangles.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':analyze(sys.argv[1])
