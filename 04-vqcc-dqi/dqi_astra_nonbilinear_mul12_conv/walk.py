# SPDX-License-Identifier: Apache-2.0
from tensor import *
import subprocess,sys
def attempt(name,mode,terms,steps,seed=172901,drift=4):
    path=ROOT/'search'/name
    path.parent.mkdir(exist_ok=True)
    data=''.join('%d %d %d\n'%tuple(t) for t in terms)
    path.with_suffix('.in').write_text(data)
    run=subprocess.run([str(ROOT/'tmp/avx.exe'),str(path),mode,str(steps),str(seed),str(drift)],input=data,text=True,stdout=subprocess.PIPE,check=True)
    path.with_suffix('.log').write_text(run.stdout)
    print(name,run.stdout,flush=True)
    if len(terms)>25:return
    simple=[int(line.split()[0]) for line in path.with_suffix('.low').read_text().splitlines()]
    # Test every hyperplane containing the tensor. If a smaller solution lies
    # in the starting span, at least one such hyperplane is spanned by low ranks.
    out=rows([t[2] for t in terms],12)
    assert rank(out)==12
    b={}
    for j,t in enumerate(terms):
        x=t[2];v=1<<j
        while x:
            k=x.bit_length()-1
            if k not in b:b[k]=x,v;break
            x^=b[k][0];v^=b[k][1]
    piv=[v.bit_length()-1 for x,v in b.values()]
    # A parity check h annihilating the 12 output-mask rows has a free
    # coordinate at each nonpivot, followed by triangular elimination.
    null=[]
    for j,t in enumerate(terms):
        if j in piv:continue
        z=t[2];v=1<<j
        while z:
            k=z.bit_length()-1;z^=b[k][0];v^=b[k][1]
        null.append(v)
    assert len(null)==len(terms)-12
    # Need to contain all output columns, even if the subset spans less than the hyperplane.
    counts={}
    for i in range(1,1<<len(null)):
        h=act(null,i)
        assert not any(dot(u,h) for u in out)
        available=[s for s in simple if not dot(s,h)]
        gap=rank(available+out)-rank(available)
        counts[gap]=counts.get(gap,0)+1
    print(name,'hyperplane missing dims',counts,flush=True)
    path.with_suffix('.json').write_text(json.dumps(dict(candidate_count=len(simple),hyperplanes=(1<<len(null))-1,missing_dims=counts),indent=2))
if __name__=='__main__':
    d=json.loads((ROOT/'mixed.json').read_text())
    t=d['cross'];st=int(sys.argv[1]) if len(sys.argv)>1 else 12000000
    attempt('cross25','cross',t,st)
    attempt('unary17','wedge',d['x'],st,43771)
    w=[(a,b<<12,c) for a,b,c in json.loads((ROOT/'tower_terms.json').read_text())['terms']]
    assert len(w)==42;check(w)
    attempt('mc42','wedge',w,st,702761)
