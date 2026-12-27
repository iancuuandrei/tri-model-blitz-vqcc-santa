# SPDX-License-Identifier: Apache-2.0
"""Exact Boolean-ANF encoding for a genuine mixed depth-two search."""
from direct_sat import *
from collections import defaultdict
def prod(a,b):
    # Sparse square-free ANF. A monomial is the bitset of its inputs.
    t=set()
    for x in a:
        for y in b:t.symmetric_difference_update({x|y})
    return t
def depth(k,r,budget):
    n=k*2
    inputs=[{1<<j} for j in range(n)]
    # Compute three Karatsuba products at the rational zero place of the GF4 tower.
    # Their four involved linear forms are independent. The third pair uses the
    # sums of the first two, so this is not just a set of coordinate monomials.
    if k==12:
        F=lift()[1][0]
        M=mul
    else:
        F=[1,2];M=M4
    def basis(linear):
        forms=linear+list(1<<j for j in range(k))
        out=list(independent(forms));assert len(out)==k
        b=gauss((v,1<<j) for j,v in enumerate(rows(out,k)))
        return [red(b,1<<j) for j in range(k)]
    T=basis(F)
    p,q=inputs[0],inputs[1];t,w=inputs[k],inputs[k+1]
    first=[prod(p,t),prod(q,w),prod(p^q,t^w)]
    wires=inputs+first
    truth={(1<<i)|(1<<(j+k)):M(T[i],T[j]) for i in range(k) for j in range(k)}
    # Diagonal products are linear combinations of already available wires.
    # Omit degree one and reduce quadratics modulo the three fresh AND outputs.
    def rem(v):
        s={m for m in v if m.bit_count()>1}
        for z in first:
            if min(z) in s:
                s^=z
        return s
    first[2]=first[2]^first[0]^first[1]
    # The actual third temporary now holds z0 XOR z1 XOR z2 after two CNOTs.
    wires=inputs+first
    for z in first:
        h=truth.get(min(z),0)
        for v in z:truth[v]=truth.get(v,0)^h
    pairs=defaultdict(list)
    for i,j in combinations(range(len(wires)),2):
        for v in rem(prod(wires[i],wires[j])):pairs[v].append((i,j))
    st=time.monotonic()
    q=Query();gates=[]
    for i in range(r-3):
        a,b,c=q.word(n+3),q.word(n+3),q.word(k)
        q.add(*c);q.lt(a,b);q.lt(b,[q.XOR(x,y) for x,y in zip(a,b)])
        tv={(u,v):q.XOR(q.AND(a[u],b[v]),q.AND(a[v],b[u])) for u,v in set(sum(pairs.values(),[]))}
        gates.append((a,b,c,tv))
    for mon,terms in sorted(pairs.items()):
        h=[]
        for a,b,c,tv in gates:
            x=tv[terms[0]]
            for term in terms[1:]:x=q.XOR(x,tv[term])
            h.append(x)
        for j in range(k):q.eq([q.AND(x,gate[2][j]) for x,gate in zip(h,gates)],truth.get(mon,0)>>j&1)
    q.s.conf_budget(budget)
    res=q.s.solve_limited()
    report=dict(first_layer=3,second_layer=r-3,variables=q.n,clauses=q.clauses,conflict_budget=budget,stats=q.s.accum_stats(),
                result='UNKNOWN' if res is None else 'SAT' if res else 'UNSAT',seconds=time.monotonic()-st,
                equations_by_degree=dict(__import__('collections').Counter(z.bit_count() for z in pairs)))
    if res:
        vals=set(q.s.get_model())
        def decode(w):return sum((z in vals)<<i for i,z in enumerate(w))
        sol=[(decode(a),decode(b),decode(c)) for a,b,c,_ in gates]
        def f(x):return reduce(set.symmetric_difference,[v for j,v in enumerate(wires) if x>>j&1],set())
        z=defaultdict(int)
        for l,h,w in sol:
            for mon in rem(prod(f(l),f(h))):z[mon]^=w
        assert all(z[u]==truth.get(u,0) for u in set(z)|set(truth))
        report['terms']=sol
    q.s.delete();print(k,r,report['result'],flush=True)
    (ROOT/'search'/f'depth2_{k}_{r}.json').write_text(json.dumps(report,indent=2))
    return res
if __name__=='__main__':
    assert depth(2,4,5000) is True
    depth(12,41,9000)
