# SPDX-License-Identifier: Apache-2.0
"""Rank obstruction for the complete one-row Cauchy pencil over subfields.
Use the small-rank extension slice, not a particular interpolation algorithm.
Also bound arbitrary partitions by source places and stream choices."""
from coords import *
from math import ceil
import itertools
from collections import Counter
def product(x,y):return tuple(map(int,Z.km(np.array(x),np.array(y),0)))
def sum2(x,y):return x[0]^y[0],x[1]^y[1]
def power(x,h):
    y=(1,0)
    while h:
        if h&1:y=product(y,x)
        x=product(x,x);h//=2
    return y
def trcheck():
    # Product A=(a0,a1)*(b0,b1) gives A0 + t A1 via
    # [[1,t],[t,d_j+t]], with determinant t^2+t+d_j.
    x=np.arange(4096,dtype=np.int32)
    roots=[];dets=[]
    for j,d in enumerate(Z.d):
        assert not np.any((Z.sq^x)==d)
        a=int(np.flatnonzero((Z.sq^x)==(d^Z.d[0]))[0])
        t=(a,1)
        assert power(t,4096)==(a^1,1)
        row=[]
        for i in range(8):
            det=sum2(product(t,t),sum2(t,(Z.d[i],0)))
            assert det==(Z.delta(i,j),0)
            row.append(det[0])
        roots.append(t);dets.append(row)
    # Both field embeddings of a quadratic give the same diagonal check.
    for i in range(7):
        for j in range(i+1,8):
            assert Z.wt[i,i+1,j]
            for a,b in itertools.product(((1,0),(0,1)),repeat=2):
                v0,v1=Z.km(np.array(a),np.array(b),j)
                assert v0==(a[0]*b[0])^(Z.d[j]*a[1]*b[1])
                assert v1==(a[1]*b[0])^(a[0]*b[1])^(a[1]*b[1])
    cert=[]
    for b in (1,2,3,4,6,12):
        # Moore change of basis over the smaller field.
        q=2**b;d=12//b
        for g0 in range(2,4096):
            orbit=[g0]
            while len(orbit)<d:
                orbit.append(power((orbit[-1],0),q)[0])
            if len(set(orbit))==d:break
        moore=np.array([[power((x,0),h)[0] for h in range(d)] for x in orbit],dtype=np.int32)
        assert Z.rank(moore)==d
        assert power((orbit[-1],0),q)[0]==g0
        # The 2d coordinates of the contracting functional are
        # 1,g,..g^(d-1),t,t*g,..t*g^(d-1). They are independent
        # over GF(q) since every t above is outside GF(4096).
        cert.append(dict(subfield=q,extension_degree=d,orbit=orbit,moore_rank=Z.rank(moore),
                         bounds=[(4*d-2)*k+1 for k in range(1,8)]))
    return dict(poles=roots,determinants=dets,fields=cert)
def cap(fields):
    # Optimistic per-leaf tariffs, not lower bounds on binary complexity.
    units={2:1,4:3,8:6,16:9,64:15,4096:42}
    base=[0]+[min(99*k,42*(2*k+1)) for k in range(1,8)]
    menus=[]
    for labels in [(4096,),(16,64,4096),(8,16,64,4096),(4,8,16,64,4096),(2,4,8,16,64,4096)]:
        options=[[0]+[n*units[d['subfield']] for n in d['bounds']] for d in fields if d['subfield'] in labels]
        # Include existing ordinary 99-T quadratic products at every site.
        B=[min(c) for c in zip(base,*options)]
        dp=[0]
        for k in range(1,8):dp.append(min(B[j]+dp[k-j] for j in range(1,k+1)))
        # Every layout from max_inplace, full original cross on return.
        def cross(n,table):
            return 0 if n==0 else 2*(table[n]+99)
        inv=7*(810+557)+sum(cross(k,dp) for k in range(1,8))
        choices=[]
        for mask in range(128):
            active=[j for j in range(1,8) if mask>>(j-1)&1]
            sizes=[sum(j not in active for j in range(i+1,8)) for i in range(7)]
            pf=sum(99+366+478*j if j in active else 571+297 for j in range(1,8))
            both=pf+sum(cross(k,dp) for k in sizes)+inv
            choices.append((both,active,sizes))
        best,sites,sizes=min(choices)
        menus.append(dict(available=labels,quadratic_multipliers=True,ordinary=base,
               unit_costs={str(q):units[q] for q in labels},single_group=B,site_partitions=dp,
               optimistic_direct_delta=4*sum(x-y for x,y in zip(base,dp)),
               best_total_floor=best,best_at=sites,forward_sizes=sizes,
               optimistic_with_stream_delta=28845-best,
               selection_count=len(choices)))
    assert menus[0]['best_total_floor']==28752
    return menus
if __name__=='__main__':
    data=trcheck();dirs=cap(data['fields'])
    print('VERIFIED',[(v['subfield'],v['bounds']) for v in data['fields']])
    print('PROJECTED',[(v['available'],v['optimistic_direct_delta'],v['optimistic_with_stream_delta']) for v in dirs])
    result('slices',data,dict(menus=dirs,scope='One independent bilinear map per row and per direction. Partition by distinct sites only. Assumed word tariffs and no overhead. Not a bound on unrestricted binary circuits.'))
