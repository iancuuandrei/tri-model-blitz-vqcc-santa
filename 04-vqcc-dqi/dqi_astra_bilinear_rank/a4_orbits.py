"""A4 projection modulo all short orbit squares. All large matrices are
represented by their exact GF(2)-linear expansions with two bits per GF(4)."""
from pathlib import Path
from itertools import combinations
from functools import reduce
import json
import os
import subprocess
import fields as f
from fields import apply, mul, power, xs, coords
from orbits import packed


def kernel(cols):
    piv={}
    null=[]
    for i,x in enumerate(cols):
        tag=1<<i
        while x:
            t=x.bit_length()
            if t not in piv:
                piv[t]=(x,tag)
                break
            v,w=piv[t]
            x^=v
            tag^=w
        if not x:
            null.append(tag)
    return null


def experiment(twist,case='all',include=None):
    F,B,V,C,conv,M=f.layout(2,12)
    pairs=[(i,j) for i in range(12) for j in range(i,12)]
    def digit(t,j):
        return t>>(2*j)&3
    def times(v,c):
        lo=v&((1<<156)-1)//3
        high=v^lo
        u=(lo<<1)^high^(high>>1)
        return (u if c&2 else 0)^(v if c&1 else 0)
    def outer(u):
        return packed(2,[M[digit(u,i)][digit(u,j)] for i,j in pairs])
    def form(alpha):
        return packed(2,[F.index(xs(power(mul(alpha,v),1<<(2*i)) for i in range(12))) for v in V])
    def action(x):
        return mul(1<<twist,power(x,4))
    trace_cols=[form(1<<i) for i in range(24)]
    decode=coords(trace_cols)
    T=[apply(trace_cols,action(decode(1<<i))) for i in range(24)]
    assert all(apply(T,times(1<<i,2))==times(T[i],2) for i in range(24))
    products=[conv(mul(V[i],V[j])) for i,j in pairs]
    W=[packed(2,[digit(z,i) for z in products]) for i in range(12)]
    N=[]
    def extend(basis,x):
        try:
            coords([t for v in basis+[x] for t in (v,times(v,2))])
        except ValueError:
            return False
        basis.append(x)
        return True
    # Every short projective orbit is fixed by T^4 or T^6 up to scalar.
    if include is None:
        include=[(d,lam) for d in (4,6) for lam in (1,2,3)]
    for d,lam in include:
        cols=[reduce(lambda y,_:apply(T,y),range(d),1<<i)^times(1<<i,lam) for i in range(24)]
        space=kernel(cols)
        for x in space:
            extend(N,outer(x))
        for x,y in combinations(space,2):
            extend(N,outer(x^y)^outer(x)^outer(y))
    ordered=N[:]
    for w in W:
        assert extend(ordered,w), 'lost a multiplication direction'
    for i in range(78):
        extend(ordered,1<<(2*i))
    assert len(ordered)==78
    ordered=N+ordered[len(N)+12:]+W
    project=coords([t for v in ordered for t in (v,times(v,2))])
    Q=[project(1<<(2*i))>>(2*len(N)) for i in range(78)]
    name=f'cyclic_a4_t{twist}'+('' if case=='all' else '_'+case)
    inp=f'{len(N)}\n'+' '.join(map(str,T))+'\n'+' '.join(map(str,Q))+'\n'
    Path('results',name+'.in').write_text(inp)
    binary='./a4_orbits.exe' if os.name=='nt' else './a4_orbits'
    res=subprocess.run([binary,case],input=inp,capture_output=True,text=True,check=True)
    data=json.loads(res.stdout)
    data.update(twist=twist,short_square_dimension=len(N),ambient_dimension=78,cap=32,
                case=case,include=include)
    Path('results',name+'.json').write_text(json.dumps(data,indent=2))
    print(name,'regular checks',data['regular_pairs_tested'],'exceptional checks',
          data['exceptional_pairs_tested'],'surviving pairs',len(data['candidate_pairs']),flush=True)


def refine():
    # Two length-12 orbits leave eight slots. A 6-orbit rules out every
    # 4-orbit. Two 4-orbits leave no other slots. Otherwise only periods
    # 1, 2 and 3 can accompany one 4-orbit.
    experiment(0,'no4',[(6,1)])
    for c in (1,2,3):
        experiment(0,f'one4_{c}',[(2,1),(3,1),(4,c)])
    for c,d in combinations((1,2,3),2):
        experiment(0,f'two4_{c}{d}',[(4,c),(4,d)])


if __name__=='__main__':
    for t in (1,0,2):
        experiment(t)
    refine()
