# SPDX-License-Identifier: Apache-2.0
"""A checkable product bound on the row-preserving #69 subclass. The proof
restricts x to legal samples only to *lower bound* full ranks."""
from chronology import *
import struct
def grouped(z):
    # Partition each source adder interface, and charge arbitrary isolated
    # non-adder data transformations modulo any invertible affine relabeling.
    stages=['']*len(z.c.ops)
    end=z.c.tags[-1][0]
    f=z.c.ops[:end];u=z.c.rev(f);assert z.c.ops[-len(u):]==u
    rev=len(z.c.ops)-len(u)
    at=rev
    for (i,key,_),(j,_,_) in zip(reversed(z.c.tags[:-1]),reversed(z.c.tags[1:])):
        p=z.c.ops[i:j]
        stages[i:j]=[key]*(j-i)
        v=z.c.rev(p);assert z.c.ops[at:at+len(v)]==v
        stages[at:at+len(v)]=[key]*len(v);at+=len(v)
    assert at==len(z.c.ops);stages[end:rev]=['END']*(rev-end)
    assert all(stages)
    inside=set();cuts=[];bits=[z.one]
    for r in z.rows:
        idx=set(range(r['begin'],r['end']))
        assert not idx&inside;inside|=idx
        assert z.choices[r['begin']]==z.choices[r['end']]==set()
        cuts.append([r['begin'],r['end'],r['stage'],r['rank_gain'],r['T']])
    single=Counter();fail=Counter();allg=Counter()
    for i,op in enumerate(z.c.ops):
        if i in inside:continue
        name=stages[i]
        if op[0] in ('CCX','CSWAP','ANDC'):
            w=z.live[i];a,b,c=op[1:4]
            assert not z.choices[i],(i,op,z.choices[i])
            p=w[a]&(w[b]^ (w[c] if op[0]=='CSWAP' else 0))
            k=rank(w+bits+[p])-rank(w+bits)
            if not k:fail[name]+=1
            single[name]+=k;allg[name]+=1
            cuts.append([i,i+1,name,k,1])
    inside_rk=sum(r['rank_gain'] for r in z.rows)
    inside_T=sum(r['T'] for r in z.rows)
    a=inside_rk+sum(single.values())
    sub=Counter()
    for r in z.rows:sub[r['stage']]+=r['rank_gain']
    raw=Counter()
    for r in z.rows:raw[r['stage']]+=r['T']
    prices={name:z.c.toffolis_exp([o for j,o in enumerate(z.c.ops) if stages[j]==name and j not in inside]) for name in set(stages)}
    assert abs(sum(prices.values())+inside_T-1465.75)<1e-8
    doc=dict(N=z.n,seed=88642,rows_sha256=digest(z.x.tobytes()),interfaces=z.rows,marked_cuts=sorted(cuts),
             measured_before_affine_rewrites=1465.75,isolated_ranks=single,isolated_raw=allg,zero_gain=fail,
             outside_expected=prices,row_expected=raw,row_ranks=sub,adder_count=len(z.rows),adder_T=inside_T,
             adder_lb=inside_rk,isolated_lb=sum(single.values()),sum_rank=a)
    m=int(refs()[-1,1]);floor=price(m,24)
    nonadder=1459.75-inside_T
    doc.update(phase_lb=floor,with_nonadder_cost_frozen=dict(fixed_nonadder=nonadder,arithmetic=inside_rk+nonadder,
        unrestricted_phase=36*(inside_rk+nonadder+floor),same_phase=36*(inside_rk+nonadder+236.101016522108)),
        with_individual_nonadder_cuts=dict(arithmetic=a,unrestricted_phase=36*(a+floor),same_phase=36*(a+236.101016522108)))
    return doc
if __name__=='__main__':
    a=grouped(Wave(sample(12288)))
    print({k:v for k,v in a.items() if k not in ('marked_cuts','interfaces')})
    write('floor',a)
