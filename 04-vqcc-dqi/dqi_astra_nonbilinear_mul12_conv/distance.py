# SPDX-License-Identifier: Apache-2.0
"""Can a binary length-21 dimension-12 code have minimum distance six?
Puncture and re-extend by parity, then project off a word of weight 6 by
taking the residual. Its 15 columns are forced by the perfect Hamming bound.
"""
from direct_sat import *
def lift_test(fix):
    q=Query()
    V=list(range(1,16))
    lines=[(i,j,i^j) for i in V for j in V if i<j<i^j]
    assert len(lines)==35 and sum(bool(set(L)&set(H)) for L,H in combinations(lines,2))==315
    # A class mod the all-ones vector on the six deleted coordinates has
    # a unique representative with last bit zero. Bit 5 is fixed by parity.
    # Choose odd representatives on the 15 point labels, with the first
    # four bits zero on the four independent columns of the parity check.
    pt={v:q.word(4) for v in V}
    for v in [1,2,4,8]:q.fix(pt[v],0)
    colors={}
    def assert_not(bits,b):
        q.add(*[-p if b>>i&1 else p for i,p in enumerate(bits)])
    for L in lines:
        bits=[q.XOR(q.XOR(a,b),c) for a,b,c in zip(*(pt[p] for p in L))]
        colors[L]=bits
        for b in range(16):
            if b.bit_count() not in (2,3):assert_not(bits,b)
    # A residual word of weight 4 is the sum of two distinct incident lines.
    # Its lift must be a nonzero even class, equivalent to distinct line colors.
    for L,H in combinations(lines,2):
        if set(L)&set(H):q.add(*[q.XOR(a,b) for a,b in zip(colors[L],colors[H])])
    if fix:
        # S6 acts transitively on ordered pairs of distinct partitions 3+3.
        q.fix(colors[(1,2,3)],7)
        q.fix(colors[(1,4,5)],11)
    q.s.conf_budget(1800000);t=time.monotonic();res=q.s.solve_limited()
    out=dict(variables=q.n,clauses=q.clauses,seconds=time.monotonic()-t,stats=q.s.accum_stats(),fixed=fix,
             result='UNKNOWN' if res is None else 'SAT' if res else 'UNSAT')
    if res is True:
        model=set(q.s.get_model())
        pts=[sum((z in model)<<j for j,z in enumerate(pt[p])) for p in V]
        pts=[x|((1^(x.bit_count()&1))<<4) for x in pts]
        code=[(i<<6)^act(pts,i)^b for i in range(1<<15) if not act(V,i) for b in (0,63)]
        assert len(set(code))==4096 and min(x.bit_count() for x in code if x)>=6
        out['labels']=pts
    q.s.delete()
    return out
def code22():
    # A length-22, dimension-12 example shows that distance alone stops at 22.
    # The residual is the extended Hamming [16,11,4] with an x^3 lift.
    from collections import Counter
    labels=[pw(i,3,M16) for i in range(16)]
    labels=[x|((1^(x.bit_count()&1))<<4) for x in labels]
    code=[(i<<6)^act(labels,i)^b for i in range(1<<16) if i.bit_count()%2==0 and not act(range(16),i) for b in (0,63)]
    assert len(set(code))==4096 and rank(code)==12 and min(x.bit_count() for x in code if x)==6
    return dict(labels=labels,enumerator=dict(Counter(x.bit_count() for x in code)))
if __name__=='__main__':
    allproofs=[]
    for fix in [True,False]:
        a=lift_test(fix);allproofs.append(a);print(a,flush=True)
        (ROOT/'search/distance.json').write_text(json.dumps(allproofs,indent=2))
    (ROOT/'search/code22.json').write_text(json.dumps(code22(),indent=2))
