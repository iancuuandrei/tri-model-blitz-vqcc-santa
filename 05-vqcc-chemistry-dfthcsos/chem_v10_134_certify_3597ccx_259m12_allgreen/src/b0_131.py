# SPDX-License-Identifier: Apache-2.0
"""Astra 134 reconstruction of the #131 strict XOR compiler for B0.
D-CHEM-0038 supplies the rolling projection argument. Each polynomial
is specified by a coefficient mask over the 14 linear functions followed
by their 91 pairwise products. No truth tables or gates are inputs.
"""
from itertools import combinations
import leader as l
import cache89
from columns93 import gd,pack

def rolling_components(free,early,live,pending,masks):
    basis=free+early
    assert len(basis)==14 and len(l._span(basis))==14
    quad=basis+[a&b for a,b in combinations(basis,2)]
    targets=[l._mul_basis(m,quad) for m in masks]
    assert len(l._span(basis+targets))==18
    # Label the pending space by zero, and each live column by itself.
    # A solution gives a live representative modulo pending columns.
    S=l._span(pending)
    for v in live:l._add(S,v,v)
    keep=[l._solve(S,t) for t in targets]
    assert None not in keep
    R=l._span(pending)
    assert all(l._solve(R,t^k) is not None for t,k in zip(targets,keep))
    return keep

def compile131(words,row,pairs):
    seed,n,anc,start,lim,pool,cut=row['sched']
    assert (seed,n,anc,start)==(294,10,5,69)
    masks=[int(v,16) for v in row['rolling_quadratics']]
    assert len(masks)==4 and all(0<x<1<<105 for x in masks)
    def protect(step,free,early,live,pending):
        if step<row['rolling_start']:return []
        return rolling_components(free,early,live,pending,masks)
    G=[pack(col) for col in gd(words[::8,:5]).T]
    ops,meta=cache89.compile_leader_38(words,0,G,sched_seed=seed,n_threads=1,
        n_pref_lock=n,n_keep_anc_override=anc,prefix_start=start,budget=lim,
        pairs_cached=pairs,verify=False,pool=pool,cut=cut,hop=row['hops'],
        protect_late=protect,stream_hops=row['stream_hops'])
    assert meta['stalls']==[0,1,2,3] and meta['n_stream_steers']==101
    assert meta['n_extra_185']==meta['n_term']==0
    assert (meta['lo'],meta['hi'],meta['W'])==(4,179,96)
    assert not any(o[0] in ('CCZ','Z_POW') for o in ops)
    # Strict XOR has no incoming word controls outside the public CX fanouts.
    return ops,meta

