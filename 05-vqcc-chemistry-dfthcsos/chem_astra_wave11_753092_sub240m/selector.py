# SPDX-License-Identifier: Apache-2.0
"""Restricted four-indicator experiment on the actual local 4+7 factorizations."""
from linear import *
import itertools
def probe(k):
    # Evaluate each high and low coordinate and mixed write on exactly
    # the complete banks. Keeping fewer rows only weakens the no-drop test.
    mask=(1<<1216)-1
    wires={j:sum(((i>>j)&1)<<i for i in range(1216)) for j in range(11)}
    wires[128]=mask
    def read(items):
        t=0
        for j in items:t^=wires[int(j)if j!='~' else 128]
        return t
    W=[];selected=[]
    for line in Path('plans',f'angle_k_{k}.plan').read_text().splitlines():
        p=line.split()
        if p[0]!='s':continue
        i=int(p[1]);mid=p.index('*');stop=p.index('>')if '>' in p else len(p)
        x=read(p[3:mid]);y=read(p[mid+1:stop])
        if i>=46:wires[i]=x&y;continue
        fan=(1<<(i-11))|sum(1<<(int(j)-11)for j in p[stop+1:])
        W.append((x,y,fan))
    S=list(wires.values())
    def marginal(U):
        T=span([x&U for x in S]);n=len(T)
        for x,y,_ in W:add(T,x&y&U,0)
        return len(T)-n
    unaries=[sum(1<<j for j in range(i,1216,16))for i in range(16)]
    # Test outside each potential main code. The larger three-code test
    # also leaves the two proposed secondary codes completely unconstrained.
    single=[marginal(mask^v)for v in unaries]
    three=marginal(mask^unaries[6]^unaries[7]^unaries[15])
    # On a disjoint group arbitrary direct displacement absorbs u*v.
    # Solve all linearized control shifts on the proposed sets of 11.
    # A full rank test is stronger than testing one output displacement.
    def group(h):
        width=len(h)
        def project(x):return sum(((x>>(16*i+15))&1)<<j for j,i in enumerate(h))
        F=span(f for x,y,f in W)
        cols=[((1<<width)-1)*sum(1<<(j*width)for j in bits(f))for f,_ in F.values()]
        for x,y,f in W:
            scatter=sum(1<<(j*width)for j in bits(f))
            cols.extend([project(x)*scatter,project(y)*scatter])
        return len(span(cols)),width*len(F)
    block=[group(list(range(i,i+11)))for i in (0,11,22,33)]
    return dict(k=k,writes=len(W),rank_all=marginal(mask),outside_one=single,outside_6_7_15=three,
                four_groups=block,full_group_rank=sum(a==b for a,b in block))
if __name__=='__main__':
    report=[probe(k) for k in CODED]
    print([(r['k'],r['writes'],min(r['outside_one']),r['outside_6_7_15'],r['four_groups']) for r in report])
    Path('selector.json').write_text(json.dumps(report,indent=2))
