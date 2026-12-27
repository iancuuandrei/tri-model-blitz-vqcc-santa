# SPDX-License-Identifier: Apache-2.0
"""Exact quadratic support tests for each unit pencil and the trace restrictions."""
from tensor import *
import itertools
from collections import Counter
import csv
def projections(Q,n):
    return [add(wedge(a,b) for a,b,w in Q if w>>i&1) for i in range(n)]
def subfield():
    g=next(x for x in range(2,4096) if pw(x,4)^x^1==0)
    return [act([pw(g,i) for i in range(4)],x) for x in range(16)]
def compose(t,p):
    cols=[mul(p,1<<i) for i in range(12)]
    def f(a):return a|(sum(dot(a,z)<<i for i,z in enumerate(cols))<<12)
    return [(f(x),f(y),z) for x,y,z in t]
def constraints(t,pts):
    allrows=[];out={};terms=[]
    for i,p in enumerate(pts,1):
        pp=compose(t,p)
        allrows+=projections(pp,12)
        terms.extend((a,b) for a,b,w in pp)
        if i>=7 and i%2:
            core=rank(allrows)
            subset=len(choose_pairs(terms,allrows))
            out[i]=(core,subset)
    return out
def trace(x,k=12):return add(pw(x,1<<i) for i in range(k))
def main():
    root=ROOT/'search'
    phi=subfield()
    choices=[i for i in range(2,16) if i<pw(i,4,M16)]
    d=lift()
    assert len(choices)==6
    # Compare every unordered 3-of-6 quadratic place subset (one root orientation).
    # F4-isomorphic bases for each degree-two place are converted into GF16 exactly.
    records=[]
    for triple in combinations(choices,3):
        (c,x,y),_=lift(2,triple)
        check(c+x+y)
        for side,t in [('x',x),('y',[(a>>12,b>>12,w) for a,b,w in y])]:
            for m,(rk,sz) in constraints(t,phi[1:]).items():
                records.append(dict(places=' '.join(map(str,triple)),side=side,m=m,dimension=rk,dictionary_ands=sz,
                    separate_orbit_cost=92*m+3*sz,
                    independent_row_lower_bound=92*m+3*rk,
                    existing=min(126*m,95*m+240)))
    with (root/'orbit.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=records[0].keys());writer.writeheader();writer.writerows(records)
    print('min dimensions and implemented subset cost',flush=True)
    for m in (7,9,11,13,15):
        rs=[x for x in records if x['m']==m]
        print(m,min(x['dimension'] for x in rs),min(x['dictionary_ands'] for x in rs),min(x['independent_row_lower_bound'] for x in rs),min(x['separate_orbit_cost'] for x in rs),rs[0]['existing'],flush=True)
    # The single-error input with magnitude 2 at position 0 is legal.
    assert mul(2,2)==4 and mul(2,2)!=2
    assert [trace(1<<j) for j in range(12)]==[0]*11+[1]
    assert 1^pw(1,64)==0 and mul(2048,1)==2048
    for z in range(4096):
        assert pw(z,4096)==z
        u,v=z,z^2048
        assert mul(u,v)^mul(u,2048)==mul(u,u)
        assert mul(mul(u,v),mul(u,v))==mul(mul(u,u),mul(v,v))
    scan=[]
    for d in range(1,8):
        normal=99*d;compressed=42*(2*d+1)
        scan.append(dict(later_places=d,uncompressed=normal,pencil=compressed,selected=min(normal,compressed)))
    assert sum(4*(row['selected']+99) for row in scan)==13200
    r=dict(pencil_rows=scan,border_pair70=70*17+28,border_pair67=67*17+34,
           batched_inverse_two_scalars=3*42+59,separate_inverse_two_scalars=2*59,
           ordinary_norm_pair=84,total_product_pair_with_shared_square=42,
           derivative_jet_identity='s V + a U = s^2 v for U=s u, V=s v+a u in characteristic 2',
           trace_mask=2048,trace_projection_counterexample=[2048,1,0,0],
           relative_trace_counterexample=[1,1],binary_power_counterexample=dict(position=0,magnitude=2,S1=2,S2=2,S1_squared=4))
    (root/'converter-algebra.json').write_text(json.dumps(r,indent=2))
if __name__=='__main__':main()
