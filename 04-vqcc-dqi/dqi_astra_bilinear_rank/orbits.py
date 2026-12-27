"""Symmetric, projectively Frobenius-stable supports. Generate and verify C++ input."""
from collections import Counter
import json
from pathlib import Path
import subprocess
import fields as f


def packed(b,v):
    return sum(x<<(b*i) for i,x in enumerate(v))


def experiment(b,twist,limit):
    n=12//b
    F,B,V,C,conv,M=f.layout(b,n)
    def relative_trace(x):
        return F.index(f.xs(f.power(x,1<<(b*i)) for i in range(n)))
    # Precompute the small-field linear forms Tr(alpha*x). A trace-dual
    # coefficient alpha represents each input functional exactly once.
    trace=[relative_trace(1<<j) for j in range(12)]
    def tr(x):
        return f.apply(trace,x)
    def form(a):
        return packed(b,[tr(f.mul(a,v)) for v in V])
    def outer(u):
        z=[u>>(i*b)&((1<<b)-1) for i in range(n)]
        return packed(b,[M[z[i]][z[j]] for i in range(n) for j in range(i,n)])
    def representative(a):
        return min(f.mul(a,c) for c in F[1:])
    h=1<<twist
    seen=set()
    orbits=[]
    alphas=[representative(a) for a in range(1,4096)]
    for a in sorted(set(alphas)):
        if a in seen:
            continue
        x=a
        seq=[]
        while x not in seen:
            seen.add(x)
            seq.append(form(x))
            x=representative(f.mul(h,f.power(x,1<<b)))
        assert x==a and n%len(seq)==0
        orbits.append(seq)
    assert len(seen)==4095//(len(F)-1)
    assert len({u for o in orbits for u in o})==len(seen)
    cols=[conv(f.mul(V[i],V[j])) for i in range(n) for j in range(i,n)]
    W=[packed(b,[(v>>(i*b))&((1<<b)-1) for v in cols]) for i in range(n)]
    # For A2, a normal orbit in the contraction space. P(F)=(1+F^2)(1+F^6)
    # annihilates all supports of periods 1, 2, 3, 4 or 6.
    pw=[]
    if b==1:
        alpha=next(v for name,v in f.binary_bases() if name=='normal')
        slices=[packed(1,[tr(f.mul(a,z)) for z in cols]) for a in alpha]
        f.coords(slices)
        verify_span=f.coords(W)
        for z in slices:
            verify_span(z)
        for i in range(12):
            pw.append(f.xs(slices[(i+j)%12] for j in (0,2,6,8)))
    name=f'cyclic_b{b}_t{twist}'
    src=Path('results',name+'.in')
    with src.open('w') as stream:
        print(b,n,limit,len(orbits),file=stream)
        print(*W,file=stream)
        if pw:
            print(*pw,file=stream)
        for o in orbits:
            print(len(o),*(outer(u) for u in o),file=stream)
    result=subprocess.run(['./cyclic',str(src)],capture_output=True,text=True,check=True)
    data=json.loads(result.stdout)
    data.update(base_bits=b,twist=twist,cap=limit,projective_points=len(seen),
                orbit_counts=dict(Counter(len(o) for o in orbits)))
    if data['hits']:
        support=[u for index in data['support'] for u in orbits[index]]
        # Reconstruct the coefficients over F2 or F4 by solving each output slice.
        # Remove dependent product columns, retaining their original indices.
        independent=[]
        columns=[]
        for u in support:
            mult=[packed(b,[M[(outer(u)>>(b*j))%(1<<b)][1<<i] for j in range(n*(n+1)//2)])
                  for i in range(b)]
            try:
                f.coords(columns+mult)
            except ValueError:
                continue
            columns.extend(mult)
            independent.append(u)
        inv=f.coords(columns)
        coeff=[inv(w) for w in W]
        rows=[(u,u,packed(b,[(v>>(i*b))%len(F) for v in coeff])) for i,u in enumerate(independent)]
        rows=[row for row in rows if row[2]]
        f.verify(b,n,rows)
        from extras import write_terms
        write_terms(f'results/{name}.r{len(rows)}.txt',b,n,rows)
    Path('results',name+'.json').write_text(json.dumps(data,indent=2))
    print(name,data,flush=True)


if __name__=='__main__':
    for twist in range(3):
        experiment(2,twist,13)
    experiment(1,0,41)
